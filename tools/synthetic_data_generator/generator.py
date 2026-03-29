import json
import random
import argparse
from tqdm import tqdm

class SyntheticSampler:
    def __init__(self, pack_path, index_path, template_quota=5000, semantic_quota=2000, clip_quota=100, base_seed=42):
        with open(pack_path, "r", encoding="utf-8") as f:
            pack = json.load(f)
            
        with open(index_path, "r", encoding="utf-8") as f:
            self.index = json.load(f)
            
        self.rng = random.Random(base_seed)
        self.pack = pack
        self.templates = pack['templates']
        self.slot_pools = pack['slot_pools']
        self.verb_masks = pack.get('compatibility', {}).get('verb_masks', {})
        self.curriculum = pack.get('curriculum', {})
        self.lexicon = pack.get('english_lexicon', {})
        
        # Diversity Controls
        self.max_template = template_quota
        self.max_semantic = semantic_quota
        self.max_clip = clip_quota
        
        self.usage = {"templates": {}, "semantic": {}, "clips": {}}
        
        # Intent Index: Which templates are driven by which slots
        self.head_to_templates = {}
        self._build_intent_index()

    def _build_intent_index(self):
        """
        Identify the 'driving head' of each template.
        Preference: Explicitly declared 'head_slot' > ACTION_* > MOTION_*.
        """
        for t in self.templates:
            head = t.get("head_slot")
            if not head:
                # Heuristic: First Action or Motion slot
                for slot in t["gloss_pattern"]:
                    if slot in self.slot_pools and (slot.startswith("ACTION") or slot.startswith("MOTION")):
                        head = slot
                        break
            
            t["_head_slot"] = head # Internal cache
            if head:
                if head not in self.head_to_templates:
                    self.head_to_templates[head] = []
                self.head_to_templates[head].append(t)
    def reset_epoch(self, decay_factor=0.5):
        """
        Instead of clearing usage, we decay it.
        This provides cross-epoch memory: a frequently used clip in Epoch 0 
        is still partially 'charged' in Epoch 1, forcing variety over time.
        """
        for category in self.usage:
            for key in self.usage[category]:
                self.usage[category][key] *= decay_factor

        
    def _en(self, token, role=None):
        val = self.lexicon.get(token, token.lower())
        if role == 'subject' and val == 'i':
            return 'I'
        return val
        
    def _choose_from_slot(self, slot_name, verb=None):
        pool = self.slot_pools.get(slot_name, [])
        if verb and slot_name.startswith("OBJECT_"):
            base_pool = list(pool)
            allowed = self.verb_masks.get(verb, {}).get("object_tokens", [])[:]
            if not allowed:
                 for dep in self.verb_masks.get(verb, {}).get("object_slots", []):
                     if dep == slot_name:
                         allowed.extend(self.slot_pools.get(dep, []))
                 if not allowed:
                     for dep in self.verb_masks.get(verb, {}).get("object_slots", []):
                         allowed.extend(self.slot_pools.get(dep, []))
            
            if allowed:
                allowed = set(allowed)
                inter = [x for x in base_pool if x in allowed]
                pool = sorted(inter if inter else list(allowed))
        elif verb and slot_name.startswith("PLACE_"):
            allowed = []
            for dep in self.verb_masks.get(verb, {}).get("place_slots", []):
                 allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                pool = sorted(set(allowed))
        elif verb and slot_name == "PERSON_TARGET":
            allowed = []
            for dep in self.verb_masks.get(verb, {}).get('person_slots', []):
                 allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                 pool = sorted(set(allowed))
                 
        if not pool:
            raise ValueError(f"No pool for slot {slot_name} with verb={verb}")
            
        # We also need to check if the chosen semantic gloss actually exists in our Arrow Index!
        # Because we only want to generate things we can actually stitch.
        valid_pool = []
        for token in pool:
             if token in self.index["semantic_to_surface"] and \
                len(self.index["semantic_to_surface"][token]) > 0:
                  
                  # Verify we have at least one sample row for at least one surface variant
                  has_samples = False
                  for surf in self.index["semantic_to_surface"][token]:
                       if len(self.index["surface_to_samples"].get(surf, [])) > 0:
                           has_samples = True
                           break
                  if has_samples:
                      valid_pool.append(token)
                      
        if not valid_pool:
             raise ValueError(f"No usable isolated clip samples for any token in slot {slot_name} with verb={verb}")
             
    def _get_semantic_weights(self, pool):
        """
        Hybrid Balancing:
        - Soft: Weight = 1 / (1 + usage)
        - Hard: If usage >= max_semantic, weight = weight * 0.01 (loose cap)
        """
        weights = []
        for t in pool:
            usage = self.usage["semantic"].get(t, 0)
            weight = 1.0 / (1.0 + usage)
            
            # Loose Hard Cap
            if self.max_semantic > 0 and usage >= self.max_semantic:
                weight *= 0.01
                
            weights.append(weight)
        return weights

    def _choose_from_slot(self, slot_name, verb=None):
        pool = self.slot_pools.get(slot_name, [])
        if verb and slot_name.startswith("OBJECT_"):
            base_pool = list(pool)
            allowed = self.verb_masks.get(verb, {}).get("object_tokens", [])[:]
            if not allowed:
                 for dep in self.verb_masks.get(verb, {}).get("object_slots", []):
                     if dep == slot_name:
                         allowed.extend(self.slot_pools.get(dep, []))
            
            if allowed:
                allowed = set(allowed)
                inter = [x for x in base_pool if x in allowed]
                pool = sorted(inter if inter else list(allowed))
        elif verb and slot_name.startswith("PLACE_"):
            allowed = []
            for dep in self.verb_masks.get(verb, {}).get("place_slots", []):
                 allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                pool = sorted(set(allowed))
        elif verb and slot_name == "PERSON_TARGET":
            allowed = []
            for dep in self.verb_masks.get(verb, {}).get('person_slots', []):
                 allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                 pool = sorted(set(allowed))
                 
        if not pool:
            raise ValueError(f"No pool for slot {slot_name} with verb={verb}")
            
        # Check if samples exist in Arrow Index
        valid_pool = []
        for token in pool:
             if token in self.index["semantic_to_surface"] and \
                len(self.index["semantic_to_surface"][token]) > 0:
                  
                  has_samples = False
                  for surf in self.index["semantic_to_surface"][token]:
                       if len(self.index["surface_to_samples"].get(surf, [])) > 0:
                           has_samples = True
                           break
                  if has_samples:
                      valid_pool.append(token)
                      
        if not valid_pool:
             raise ValueError(f"No usable isolated clip samples for any token in slot {slot_name} with verb={verb}")
             
        # Hybrid Selection
        weights = self._get_semantic_weights(valid_pool)
        chosen = self.rng.choices(valid_pool, weights=weights, k=1)[0]
        
        self.usage["semantic"][chosen] = self.usage["semantic"].get(chosen, 0) + 1
        return chosen
        
    def sample_one(self, sample_seed, phase="phase_a"):
        # Apply deterministic seed for this specific sample
        self.rng.seed(sample_seed)
        
        # 1. Filter viable templates by phase
        viable_templates = [t for t in self.templates if t.get("curriculum_stage", "phase_z") <= phase]
        
        # Pass A: Template Selection (Quota aware)
        if self.max_template > 0:
            unfilled = [t for t in viable_templates if self.usage["templates"].get(t["name"], 0) < self.max_template]
            if not unfilled:
                self.usage["templates"] = {}
                unfilled = viable_templates
            viable_templates = unfilled
            
        weights = [t.get("sampling_weight", 1.0) for t in viable_templates]
        t = self.rng.choices(viable_templates, weights=weights, k=1)[0]
        
        # Increment template quota
        self.usage["templates"][t["name"]] = self.usage["templates"].get(t["name"], 0) + 1
        
        # Pass B: Intent/Head Selection
        mapping = {}
        head_slot = t.get("_head_slot")
        current_verb = None
        
        if head_slot:
            # Pick the semantic head first to drive the narrative
            current_verb = self._choose_from_slot(head_slot)
            mapping[head_slot] = current_verb
            
        semantic_glosses = []
        surface_glosses = []
        clip_recipes = []
        
        # Pass C: Fill everything else
        for token in t["gloss_pattern"]:
             if token in mapping:
                 semantic_val = mapping[token]
             elif token in self.slot_pools:
                 semantic_val = self._choose_from_slot(token, current_verb)
                 mapping[token] = semantic_val
             else:
                 semantic_val = token
                 mapping[token] = token
                 
             semantic_glosses.append(semantic_val)
             
             surface_opts = self.index["semantic_to_surface"].get(semantic_val, [])
             surface_opts = [o for o in surface_opts if len(self.index["surface_to_samples"].get(o, [])) > 0]
             
             if not surface_opts:
                 return None
                 
             chosen_surf = self.rng.choice(surface_opts)
             surface_glosses.append(chosen_surf)
             clip_opts = self.index["surface_to_samples"][chosen_surf]
             
             if self.max_clip > 0:
                 unfilled_clips = [c for c in clip_opts if self.usage["clips"].get(c["row_index"], 0) < self.max_clip]
                 if unfilled_clips:
                     clip_opts = unfilled_clips
                      
             chosen_clip = self.rng.choice(clip_opts)
             self.usage["clips"][chosen_clip["row_index"]] = self.usage["clips"].get(chosen_clip["row_index"], 0) + 1
             clip_recipes.append(chosen_clip)
             
        english = t["english_pattern"]
        for k, v in mapping.items():
            role = 'subject' if 'SUBJECT' in k else None
            english = english.replace('{' + k + '}', self._en(v, role=role))
            
        return {
             "template": t["name"],
             "semantic_glosses": semantic_glosses,
             "surface_glosses": surface_glosses,
             "clips": clip_recipes,
             "english": english
        }

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic gloss recipes mapped to Arrow rows.")
    parser.add_argument("--pack-path", required=True)
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--phase", type=str, default="phase_a")
    parser.add_argument("--output", required=True)
    
    args = parser.parse_args()
    
    sampler = SyntheticSampler(args.pack_path, args.index_path)
    
    seen = set()
    manifest = []
    
    print(f"Generating {args.num_samples} unique recipes for {args.phase}...")
    
    pbar = tqdm(total=args.num_samples)
    tries = 0
    max_tries = args.num_samples * 50
    
    while len(manifest) < args.num_samples and tries < max_tries:
        item = sampler.sample_one(phase=args.phase)
        tries += 1
        
        if not item: continue
        
        dedupe_key = (" ".join(item['surface_glosses']), item['english'])
        
        if dedupe_key not in seen:
            seen.add(dedupe_key)
            manifest.append(item)
            pbar.update(1)
            
    pbar.close()
    
    print(f"Saving {len(manifest)} valid unique recipes to {args.output}")
    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
         json.dump({"recipes": manifest}, f, indent=2)

if __name__ == "__main__":
    main()
