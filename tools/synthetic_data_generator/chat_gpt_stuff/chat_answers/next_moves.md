Nice catch. That bug explains the weird epoch behavior cleanly.

And the overnight run tells us something important:

This is **not just “finite 100k memorization” anymore**. With the sampler bug fixed, the model still drives train loss near zero while the validation exact-match metric stays roughly flat around 0.30–0.32 and validation loss bottoms early, then rises. That means the next bottleneck is now more likely **distribution narrowness + overconfident optimization**, not simply “need more random samples.”

Your current setup is still very narrow in a few important ways:

* training is still locked to **`phase_a`**
* one epoch is **100,000** synthetic samples
* quotas are relatively loose: `template_quota=10000`, `semantic_quota=5000`, `clip_quota=500`
* loss is plain **CrossEntropy**
* LR is still **0.001**
* warmup is only **5 epochs**
* decoder predicts over a **49,152-token** target vocabulary with a 2-layer decoder on top of a 256-dim encoder. 

By contrast, your best classifier config used **label smoothing 0.1** and a longer **15-epoch warmup**, which is a safer optimization regime for a model that can otherwise become very confident very fast. 

## What I think you should do next

### 1) Do **not** prioritize better interpolation yet

I would still keep interpolation as-is for the next round.

Your graphs say the model is already learning the synthetic training world extremely well. That means seam realism is probably **not** the main blocker yet. The bigger issue is that the synthetic world is still too compressible.

So I would **not** spend the next cycle on learned stitching or fancy interpolation.

### 2) First fix optimization/calibration

This is the cheapest next experiment, and I think it has a high chance of helping.

Change these first:

* switch seq2seq loss from plain cross-entropy to **label smoothing**, probably **0.05 or 0.1**
* reduce LR from **1e-3** to **3e-4 or 5e-4**
* increase warmup from **5** to **10–15 epochs**
* keep early stopping / best-checkpoint logic, because your best validation point is clearly early

Why:

* your current curves look like classic **overconfidence**: train loss goes to zero, val loss gets worse, val exact-match barely moves
* label smoothing directly attacks that
* lower LR + longer warmup should reduce the sharp “memorize the narrow synthetic manifold” behavior

## 3) Widen the generator distribution before changing the model

Right now `phase_a` is too restrictive. Even with random seeds, if the generator is drawing from a narrow family of short, simple sentence structures, the model will still saturate on that support.

So the next generator change should be:

* stop training on **phase_a only**
* move to a **mixed curriculum**

I would do something like:

* epochs 0–10: 80% phase_a, 20% phase_b
* epochs 10–25: 50% phase_a, 40% phase_b, 10% phase_c
* epochs 25+: 30% phase_a, 50% phase_b, 20% phase_c

The exact percentages can move, but the key is:

* more structure variety
* more sentence lengths
* more syntax families
* not just “more random draws from the same phase-A world”

## 4) Tighten the reuse quotas a lot

These current quotas are still permissive for a 100k-sample epoch:

* `template_quota=10000`
* `semantic_quota=5000`
* `clip_quota=500` 

That means in one epoch:

* one template family can occupy up to 10% of all samples
* one semantic concept can appear 5,000 times
* one exact isolated clip can be reused 500 times

That is enough for memorization pressure.

I would move to something closer to:

* **template quota**: 2,000–3,000
* **semantic quota**: 500–1,000
* **exact clip quota**: 20–50

Not because those exact numbers are sacred, but because the current values are too loose for the kind of diversity you want.

A good rule of thumb is:

* template family max: around **2–3%** of an epoch
* semantic concept max: around **0.5–1%**
* exact clip max: around **0.02–0.05%**

That will force real diversity instead of pseudo-diversity.

## 5) Add **cross-epoch** diversity memory

Right now your generator resets quotas every epoch:

```python
if self._sampler:
    self._sampler.reset_epoch()
```

So diversity is enforced **within** one epoch, but not across epochs.

That means the system can still revisit the same high-frequency skeletons epoch after epoch, just in different combinations.

I would add a rolling history over the last 3–5 epochs for:

* template family usage
* semantic skeleton usage
* exact clip row usage

Even a simple exponential decay counter would help.

## 6) Improve the target side before the input side

Your `recipe["english"]` target is likely still too deterministic. If the same gloss skeleton almost always maps to the same English phrasing, the model can memorize phrasing patterns instead of learning robust mapping.

So I would add **2–4 controlled English realizations** per template family, not free-form paraphrasing.

Example:

* `I WANT WATER`
* “I want water.”
* “I would like water.”
* “Can I have water?”
* “I need some water.”

Keep them semantically aligned and domain-safe, but not identical.

That broadens the decoder target distribution without making it chaotic.

## 7) Add better metrics now

`SeqAccuracy` as exact full-sequence match is too brittle by itself, especially with a 49k tokenizer.

Add at least:

* **token accuracy**
* **chrF**
* **BLEU**
* maybe normalized edit distance

Your graph can look “flat” on exact match while token-level quality is still improving. Right now you do not have enough visibility.

## 8) I would not change the tokenizer yet

Even though 49,152 output classes is big, I would still keep the SmolLM2 tokenizer for now because you chose it intentionally for future compatibility, and changing tokenizer now would confound the next experiment. 

I would first try:

* label smoothing
* lower LR
* longer warmup
* broader phase mix
* tighter quotas

before touching tokenizer choice.

## 9) Small stitching tweak, but only a small one

I still would not make stitching the main effort, but one cheap change is worth doing:

Your overlap scoring currently uses only:

```python
self.high_value_joints = [44, 65]
self.max_overlap = 3
```

So you are effectively seam-scoring on a very tiny joint subset and with a very short overlap. I would make just this small upgrade:

* increase `max_overlap` from **3** to **5–7**
* score using a few more joints:

  * wrists
  * elbows
  * hand roots

That is cheap, and it may help without turning stitching into the main project.

## My recommended order of experiments

### Run A: optimization regularization

Keep the generator mostly as-is, but change:

* CE → label smoothing 0.05 or 0.1
* LR 1e-3 → 3e-4 or 5e-4
* warmup 5 → 10–15
* add token accuracy + chrF

### Run B: broader synthetic curriculum

Then change:

* phase_a only → mixed A/B/C
* lower quotas substantially
* add cross-epoch diversity memory

### Run C: target-side variation

Then add:

* 2–4 controlled English realizations per template family

### Run D: minor stitching improvement

Only after that:

* overlap 3 → 5–7
* better seam joint set

## My honest read of the curves

What I see is not “the whole idea failed.”

What I see is:

* the pipeline clearly learns something
* the online generator bug is fixed
* the current synthetic world is still too easy / narrow
* the optimizer is letting the decoder become too confident too quickly

So I would **not** pivot away from the synthetic strategy.

I would do **one optimization-focused run and one diversity-focused run** before touching interpolation or architecture.

The single next config I’d try first is:

* `loss: LabelSmoothing(smoothing=0.1)`
* `lr: 0.0005`
* `warmup_epochs: 12`
* `phase: mixed_a_b`
* `template_quota: 2500`
* `semantic_quota: 750`
* `clip_quota: 40`

That is the first run I’d want to see.
