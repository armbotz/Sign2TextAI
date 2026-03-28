# ASL synthetic generation final package

This folder is the implementation-ready handoff for the synthetic sentence generator.

## What changed in the final pass
- Preserved the two-layer canonical design from the second pass.
- Added explicit slot pools for generation.
- Added verb compatibility masks to reduce nonsense combinations.
- Added a curriculum and sampling contract for 2-10 gloss synthetic generation.
- Added a reference Python sampler so the builder does not have to infer behavior from JSON alone.

## Recommended starting point
Use **generator_pack_final.json** as the main spec and **reference_generator.py** as executable reference behavior.

## Files and what the agent should do with them

### 1. canonical_entries_final.json
Use this as the master vocabulary registry.
Each canonical generation gloss contains:
- `surface_variants`: actual ASL Citizen labels available for retrieval and stitching
- `strict_variants`: stricter recognition-space variants
- `slot_categories`: grammatical / semantic tags
- `domain_categories`: domain tags such as clinic, school, and daily life
- `generation_status`: `allowed_core`, `allowed_extended`, or `avoid_early`

Agent guidance:
- Sample sentence templates from canonical generation glosses.
- When rendering a sentence into stitched sign clips, choose a random `surface_variant` from the selected canonical gloss.
- Exclude `avoid_early` during the first synthetic phases.

### 2. compatibility_masks_final.json
Use this to enforce semantic constraints during sampling.
It provides:
- `slot_pools`: named pools like SUBJECT_CORE, OBJECT_MEDICAL, PLACE_SCHOOL
- `verb_masks`: allowed object/place/person pools per verb

Agent guidance:
- If a template contains a masked verb slot, resolve the verb first.
- Then sample dependent object/place/person slots only from that verb's allowed pools.
- If a verb has no mask, fall back to the raw slot pool.

### 3. template_families_final.json
Use this as the grammar template library.
Each template includes:
- `gloss_pattern`
- `english_pattern`
- `curriculum_stage`
- `sampling_weight`
- optional `compatibility`

Agent guidance:
- Start with `phase_a` templates only.
- Expand to `phase_b` and `phase_c` only after the seq2seq model learns short structures.
- Respect the provided `sampling_weight` values instead of uniform template sampling.

### 4. generator_pack_final.json
Use this as the single-file contract if the agent wants one artifact only.
It bundles:
- canonical entries
- slot pools
- compatibility masks
- templates
- curriculum
- capacity estimates

Agent guidance:
- Prefer this file for implementation because it reduces cross-file coordination.

### 5. curriculum_and_sampling_plan.json
Use this to schedule synthetic-to-real mixing and prevent collapse into repetitive synthetic distributions.

Agent guidance:
- Start with phase_a synthetic only.
- Do not jump directly from synthetic-only to real-only.
- Follow the staged ratio plan and dedupe rules.

### 6. sample_synthetic_examples.json
Use this only as a sanity-check dataset.
It is not meant to be the actual training set.

Agent guidance:
- Generate a few hundred samples and compare them to the examples for structural sanity.
- Use the examples to verify that slot filling and English rendering are wired correctly.

### 7. reference_generator.py
Use this as executable reference behavior.
It is intentionally simple and conservative.

Agent guidance:
- Implement the production generator however you want, but preserve the semantics of slot resolution, verb-conditioned sampling, dedupe, and curriculum staging.

### 8. english_lexicon_final.json
Use this as the starter gloss-to-English lexicalizer for template rendering.

Agent guidance:
- Use this to render English text from sampled gloss tokens.
- It is heuristic, not linguistically perfect; keep it deterministic for early experiments.

### 9. final_pass_summary.json
Use this only for reporting and quick validation.

## Recommended data generation policy
- phase_a: lengths 2-4 primarily, some 5
- phase_b: lengths 3-6
- phase_c: lengths 4-8
- later synthetic blending: lengths 3-10 once real data is mixed in

## Recommended stitching roadmap
1. Start with fast linear interpolation plus short overlap blending and local seam smoothing.
2. Only upgrade to more complex seam interpolation if synthetic pretraining clearly beats the real-only baseline.
3. Consider a tiny learned seam infiller later, not first.

## Why this is implementation-ready
The agent no longer has to infer:
- how glosses should be merged
- how semantic generation differs from recognition labels
- which slots are safe for early generation
- how to avoid obvious nonsense combinations
- how to stage short-to-long synthetic curriculum
