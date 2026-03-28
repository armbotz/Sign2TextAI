import json, random
from collections import Counter

class SyntheticSampler:
    def __init__(self, pack_path, lexicon_path=None, seed=0):
        pack=json.load(open(pack_path))
        self.rng=random.Random(seed)
        self.pack=pack
        self.templates=pack['templates']
        self.slot_pools=pack['slot_pools']
        self.verb_masks=pack['compatibility']['verb_masks']
        self.curriculum=pack['curriculum']
        self.lexicon=json.load(open(lexicon_path)) if lexicon_path else {}

    def _en(self, token, role=None):
        val=self.lexicon.get(token, token.lower())
        if role == 'subject' and val == 'i':
            return 'I'
        return val

    def _choose_from_slot(self, slot_name, verb=None):
        pool=self.slot_pools.get(slot_name, [])
        if verb and slot_name.startswith('OBJECT_'):
            base_pool=list(pool)
            allowed=self.verb_masks.get(verb, {}).get('object_tokens', [])[:]
            if not allowed:
                for dep in self.verb_masks.get(verb, {}).get('object_slots', []):
                    if dep == slot_name:
                        allowed.extend(self.slot_pools.get(dep, []))
                if not allowed:
                    for dep in self.verb_masks.get(verb, {}).get('object_slots', []):
                        allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                allowed=set(allowed)
                inter=[x for x in base_pool if x in allowed]
                pool=sorted(inter if inter else list(allowed))
        elif verb and slot_name.startswith('PLACE_'):
            allowed=[]
            for dep in self.verb_masks.get(verb, {}).get('place_slots', []):
                allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                pool=sorted(set(allowed))
        elif verb and slot_name == 'PERSON_TARGET':
            allowed=[]
            for dep in self.verb_masks.get(verb, {}).get('person_slots', []):
                allowed.extend(self.slot_pools.get(dep, []))
            if allowed:
                pool=sorted(set(allowed))
        if not pool:
            raise ValueError(f'No pool for slot {slot_name} with verb={verb}')
        return self.rng.choice(pool)

    def sample_one(self, phase='phase_a'):
        valid=[t for t in self.templates if t['curriculum_stage'] <= phase]
        weights=[t.get('sampling_weight',1.0) for t in valid]
        t=self.rng.choices(valid, weights=weights, k=1)[0]
        mapping={}
        current_verb=None
        gloss=[]
        for token in t['gloss_pattern']:
            if token in self.slot_pools:
                value=self._choose_from_slot(token, current_verb)
                mapping[token]=value
                gloss.append(value)
                if value in self.verb_masks or token.startswith('ACTION') or token.startswith('MOTION'):
                    current_verb=value
            else:
                mapping[token]=token
                gloss.append(token)
                if token in self.verb_masks:
                    current_verb=token
        english=t['english_pattern']
        for k,v in mapping.items():
            role='subject' if 'SUBJECT' in k else None
            english=english.replace('{'+k+'}', self._en(v, role=role))
        return {'template':t['name'], 'domain':t['domain'], 'gloss_sequence':gloss, 'english':english}

    def sample_unique(self, n, phase='phase_a'):
        seen=set()
        out=[]
        tries=0
        while len(out) < n and tries < n * 50:
            item=self.sample_one(phase=phase)
            key=(' '.join(item['gloss_sequence']), item['english'])
            if key not in seen:
                seen.add(key)
                out.append(item)
            tries += 1
        return out
