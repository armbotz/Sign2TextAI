# Verification Report — Critical Blockers

Reviewed by a second agent after data pipeline reorganization. These issues **must** be resolved before `scripts/train.py` can run.

---

## BLOCKER 1: Config Points to Deleted Paths

The config `config/asl_mlp_test.yaml` references arrow files that **no longer exist**:

```yaml
# BROKEN — data/processed/ was deleted during reorganization
train_path: "G:/PythonProjects/_for_classes/Sign2TextAI/data/processed/asl_citizen_train.arrow"
val_path: "G:/PythonProjects/_for_classes/Sign2TextAI/data/processed/asl_citizen_val.arrow"
```

**Current data locations** (see `docs/data/data_documentation.md` for full details):

| Asset | Path |
|:---|:---|
| ASL Citizen raw keypoints | `data/keypoints/asl_citizen/all/` (83,399 parquet files) |
| ASL Citizen CSV splits | `data/ASLCitizen/ASL_Citizen/splits/{train,val,test}.csv` |
| How2Sign raw keypoints | `data/keypoints/how2sign/{train,val}/` (2,213 + 132 parquets) |
| How2Sign CSV | `data/How2Sign/{train,val}_raw_videos/how2sign_gloss_{train,val}.csv` |
| Arrow output dir (empty) | `data/training_ready/asl_citizen_arrow/` |

**Fix**: Config paths must point to the new `data/training_ready/asl_citizen_arrow/` directory, and the arrow files must be **generated first** by a working processor (see Blocker 2).

---

## BLOCKER 2: `ASLProcessor` Does NOT Convert Raw Keypoints to Arrow

The current `src/data/processors/asl.py` is a **generic parquet-to-arrow copier**. It reads pre-flattened parquet shards via `pd.read_parquet()` and writes them as Arrow. 

**It does NOT handle the actual raw keypoint format.** The raw parquets in `data/keypoints/asl_citizen/all/` have this **nested struct schema**:

```
frame_index: uint32
timestamp:   float32
pose:        list<struct<x, y, z: float16, visibility: float16>>   # 33 landmarks
face:        list<struct<x, y, z: float16>>                        # 468 landmarks  
left_hand:   list<struct<x, y, z: float16>>                        # 21 landmarks (or empty [])
right_hand:  list<struct<x, y, z: float16>>                        # 21 landmarks (or empty [])
```

The processor needs to do ALL of this to produce training-ready data:

1. **Read CSV splits** → get `{Video file → Gloss}` mapping per split
2. **For each video in the CSV**, load the matching `.parquet` from `data/keypoints/asl_citizen/all/`
3. **Extract nested structs** → concatenate pose(33) + face(468) + left_hand(21) + right_hand(21) = 543 landmarks per frame
4. **Select 86 landmarks** using the indices from `docs/data/data_documentation.md` Section 3 (8 pose + 36 face + 42 hands)
5. **Zero-fill empty hands** — when `left_hand` or `right_hand` is `[]` (undetected), fill with zeros (do NOT forward-fill, see hand detection rates in data doc)
6. **Flatten to tensor** → shape `(T, 86, 3)` per video (or `(T, 258)` if fully flat)
7. **Write Arrow file** with columns: `video_id` (string), `gloss` (string), `keypoints` (list of float), `length` (int32), `split` (string)
8. **Cache check** — if arrow files already exist in `data/training_ready/asl_citizen_arrow/`, skip regeneration

### Key Reference: The 86-Point Selection

The exact indices are documented in `docs/data/data_documentation.md` Section 3 and originally defined in `tools/universal-ml-v3/src/data/constants.py`. The flattening convention is:

```
Flattened 0–32:    Pose (33 total, select indices [11,12,13,14,15,16,23,24])
Flattened 33–500:  Face (468 total, select 36 specific indices — see data doc)
Flattened 501–521: Left Hand (21, select ALL)
Flattened 522–542: Right Hand (21, select ALL)
```

### Key Reference: Empty Hand Handling

- How2Sign hand detection: ~87-88%
- ASL Citizen hand detection: ~27-38% (many frames have `[]` for hands)
- Strategy: **zero-fill** empty landmarks, do NOT forward-fill (causes "floating hand" artifacts)

---

## BLOCKER 3: Training Script Data Loading Not Wired

`scripts/train.py` calls:

```python
runner.run(train_loader=None, val_loader=None)
```

Passing `None` loaders means no data flows into the model. The script needs to:

1. Run the `ASLProcessor` (or check cache) to produce arrow files
2. Instantiate `RuntimeLoaderBlock` or equivalent with the arrow file paths
3. Pass real `DataLoader` objects to `runner.run()`

---

## BLOCKER 4: No `DeepLearningRunner` Exists

The training script imports:

```python
from src.engine.runners.deep_learning import DeepLearningRunner
```

Verify this module actually exists and implements a working training loop with:
- Loss computation
- Backpropagation  
- Metric tracking
- Checkpoint saving
- AMP support (config has `use_amp: true`)

---

## Summary for the Implementing Agent

Before training can run, the execution order must be:

```
1. Build ASLCitizenProcessor that reads raw keypoint parquets + CSVs
   → selects 86 landmarks → zero-fills empty hands → writes arrow files
   → outputs to data/training_ready/asl_citizen_arrow/

2. Fix config paths to point to new arrow file locations

3. Wire data loading in train.py (processor → loader → runner)

4. Verify DeepLearningRunner exists and works

5. THEN run: scripts/train.py --config config/asl_mlp_test.yaml
```

Read `docs/data/data_documentation.md` — it is the **single source of truth** for all data schemas, paths, landmark indices, and analysis results.
