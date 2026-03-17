# ASL Citizen Dataset Reflection: The Vocabulary Synonym Ceiling

## The Discovery
During the cross-model error diagnosis (comparing the `V8` and `V12` architectures), we discovered that despite major mathematical differences in how they process spatial data, the models failed on the **exact same subset of signs**. 

Upon analyzing the intersection of these failures, it became clear that the models aren't mathematically "failing"—the ASL Citizen dataset contains semantic duplicates (synonyms) mapping to distinct class IDs.

### Examples of Semantic Collisions
- **RESCUE vs. SAFE:** Crossing forearms and pulling apart.
- **LOVE vs. HUG:** Crossing arms over the chest.
- **INJECT vs. NEEDLE:** Index/thumb pinch on the arm.
- **MOOSE vs. ANTLERS:** Hand splay on the temporal lobes.
- **BAG2 vs. BASKET2:** Mimicking holding handles.

Because the models are exclusively fed kinematic data (skeletal body coordinates), they have absolutely no contextual information to differentiate between "LOVE" and "HUG". Physically, they are the exact same sequence of micro-movements.

## The Mathematical Ceiling
Because of this structural phenomenon in the dataset's vocabulary:
**Strict Top-1 Accuracy can NEVER reach 100%.**

If the network perfectly predicts the physical gesture for "LOVE" (e.g., 99% confidence), but the human annotator arbitrarily chose the "HUG" label for that specific video, the network's loss is penalized. This artificially deflates the validation accuracy ceiling of our models, hiding how well they actually understand the spatial representations. 

In reality, your architecture has likely already "solved" these signs physically.

---

## Proposed Grading Solutions

To accurately measure the true spatial understanding of our models, we must modify how we evaluate validation performance. We shouldn't change the underlying architecture—we just need to change how we measure success.

Here are three distinct approaches we can integrate:

### 1. Top-K Accuracy Tracking (Easiest to Implement)
Instead of tracking purely whether the `argmax()` perfectly matches the label, we evaluate if the true label exists within the top 3 predictions (`Top-3 Accuracy`) or top 5 predictions (`Top-5 Accuracy`).
**Why it works:** If the model predicts `[1. LOVE, 2. HUG, 3. EMBRACE]`, a Top-3 metric will correctly reward the model for understanding the gesture, effectively bypassing the synonym trap. PyTorch Lightning and `torchmetrics` make logging Top-K metrics very simple.

### 2. Synonym Clustering / Mapping (Most Robust for Pre-training)
We create a static "Synonym Dictionary" (`synonyms_map.json`) that maps identical semantic variants to a unified "Base Class".
For example:
- `RESCUE` -> `SAFE`
- `LOVE` -> `HUG`
- `PIPE2` -> `PIPE3`

During dataloading or inside our `ClassificationMetrics` block, we map the predicted ID and the True ID to their Base Class IDs. If the Base Class IDs match, we count it as a correct Top-1 prediction. 
**Why it works:** It forces the Top-1 Accuracy metric to reflect actual kinematic understanding without artificially bloating the metric (which Top-K can sometimes do for physically dissimilar signs).

### 3. Contrastive / Metric Learning (Advanced Pipeline)
In modern representation learning, if two labels mean the same thing physically, you train the network to place them in the exact same vector space. We could transition from strict CrossEntropy classification to a Contrastive Loss system (like SupCon), where synonyms are mathematically pushed together in the embedding space.

## Immediate Recommendation
For immediate implementation, I recommend **Option 1 (Top-3 / Top-5 Accuracy) alongside our current Top-1**. 
We can easily add `torchmetrics.Accuracy(top_k=3)` and `torchmetrics.Accuracy(top_k=5)` arrays to our Validation loops inside `src/engine/runners/deep_learning.py`. This will immediately show us how much of that missing 20% accuracy is just the model answering with synonyms.

In the long run, for preparing the visual encoder for **LLM Seq2Seq logic**, **Option 2 (Synonym Clustering)** is the best choice. The LLM decoder will naturally resolve the contextual difference between "Love" and "Hug" based on the surrounding sentence structure (e.g., "I [Love] you" vs "Give me a [Hug]"). Handing the LLM a single, unified, high-confidence visual token for the underlying gesture is much cleaner than forcing the visual encoder to blindly guess the English translation.
