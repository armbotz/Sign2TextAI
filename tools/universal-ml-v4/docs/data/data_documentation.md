# Data Assets & Extraction Code — Source of Truth

Comprehensive documentation of all data assets, their schemas, storage locations, extraction pipelines, and the full anatomical landmark reference.

---

## 1. Raw Datasets

### How2Sign
- **Task**: Sentence-level Sign Language Translation (SLT)
- **CSVs**: `data/How2Sign/{train,val}_raw_videos/how2sign_gloss_{train,val}.csv`

| Column | Description |
|:---|:---|
| `VIDEO_ID` | YouTube video ID |
| `VIDEO_NAME` | Full video filename |
| `SENTENCE_ID` | Unique sentence clip identifier |
| `SENTENCE_NAME` | Sentence clip filename |
| `START_REALIGNED` | Start timestamp (seconds) |
| `END_REALIGNED` | End timestamp (seconds) |
| `SENTENCE` | **English translation** |
| `GLOSS` | **ASL gloss sequence** |

### ASL Citizen
- **Task**: Word-level Isolated Sign Language Recognition (ISLR)
- **CSVs**: `data/ASLCitizen/ASL_Citizen/splits/{train,val,test}.csv`

| Column | Description |
|:---|:---|
| `Participant ID` | Signer identifier |
| `Video file` | Video filename |
| `Gloss` | English word label |
| `ASL-LEX Code` | Lexicon reference code |

---

## 2. Keypoint Parquets (Reorganized)

Both datasets extracted with **MediaPipe Holistic**. Each file = one video, each row = one frame.

### Directory Structure

```
data/keypoints/
├── how2sign/
│   ├── train/    # 2,213 parquet files (extracted by asl-pipeline2)
│   └── val/      #   132 parquet files (extracted by asl-pipeline2)
└── asl_citizen/
    └── all/      # 83,399 parquet files (extracted by universal-ml-v3)

data/training_ready/
├── how2sign_arrow/       # V4-generated arrow files (future)
└── asl_citizen_arrow/    # V4-generated arrow files (future)
```

### Parquet Schema (Both Datasets)

```
frame_index: uint32
timestamp:   float32
pose:        list<struct<x,y,z: float16, visibility: float16>>  # 33 landmarks
face:        list<struct<x,y,z: float16>>                       # 468 or 478 landmarks
left_hand:   list<struct<x,y,z: float16>>                       # 21 landmarks ([] if undetected)
right_hand:  list<struct<x,y,z: float16>>                       # 21 landmarks ([] if undetected)
```

### Extraction Pipelines

| Dataset | Tool | MediaPipe Setting | Face Count |
|:---|:---|:---|:---:|
| How2Sign | `tools/asl-pipeline2` | `refine_face_landmarks=True`, unpinned mediapipe | **478** |
| ASL Citizen | `tools/universal-ml-v3` | default (False), `mediapipe==0.10.21` | **468** |

> [!IMPORTANT]
> **Face 478 vs 468**: `refine_face_landmarks=True` adds 10 iris landmarks (5 per eye, indices 468–477). The 86-point selection only uses face indices 0–467, so **both datasets are compatible** — no reprocessing needed.

---

## 3. The 86-Point Landmark Selection — Full Reference

Defined in [constants.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v3/src/data/constants.py).

When MediaPipe Holistic processes a frame, it outputs 4 groups of landmarks. We **flatten** them into a single 543-landmark array in this order:

```
Flattened Index Range    Source                Count
─────────────────────    ──────────────────    ─────
  0 – 32                Pose landmarks         33
 33 – 500               Face mesh landmarks   468
501 – 521               Left hand landmarks    21
522 – 542               Right hand landmarks   21
                                        Total: 543
```

From these 543, we select **86** that are most relevant to ASL recognition.

---

### 3.1 Pose Landmarks (8 selected from 33)

We select only the **upper body** — shoulders, elbows, wrists, and hips — because ASL is performed with arms and upper body. Head, face detail, lower legs, and feet are excluded.

| # | MP Pose Index | Flattened Index | Anatomical Name | Why Selected |
|:---:|:---:|:---:|:---|:---|
| 1 | 11 | 11 | Left Shoulder | Arm attachment, signing space boundary |
| 2 | 12 | 12 | Right Shoulder | Arm attachment, signing space boundary |
| 3 | 13 | 13 | Left Elbow | Arm articulation |
| 4 | 14 | 14 | Right Elbow | Arm articulation |
| 5 | 15 | 15 | Left Wrist | Hand position anchor |
| 6 | 16 | 16 | Right Wrist | Hand position anchor |
| 7 | 23 | 23 | Left Hip | Torso reference, signing space lower bound |
| 8 | 24 | 24 | Right Hip | Torso reference, signing space lower bound |

**Excluded pose landmarks** (0–10: head/face points, 17–22: fingertips/thumbs duplicated by hand model, 25–32: knees/ankles/feet):

| MP Index | Name | Reason Excluded |
|:---:|:---|:---|
| 0 | Nose | Face mesh covers this |
| 1–2 | Left eye (inner, center) | Face mesh covers this |
| 3 | Left eye outer | Face mesh covers this |
| 4–5 | Right eye (inner, center) | Face mesh covers this |
| 6 | Right eye outer | Face mesh covers this |
| 7–8 | Left/Right ear | Not relevant to signing |
| 9–10 | Mouth left/right | Face mesh covers this |
| 17–18 | Left/Right pinky | Hand model covers this |
| 19–20 | Left/Right index | Hand model covers this |
| 21–22 | Left/Right thumb | Hand model covers this |
| 25–32 | Knees, ankles, heels, feet | Lower body, not used in ASL |

---

### 3.2 Face Mesh Landmarks (36 selected from 468)

We select landmarks for **ASL grammatical markers**: eyebrow raise/furrow, eye gaze, lip shape (mouthing), and face outline. These capture non-manual signals critical to ASL grammar.

#### 3.2.1 Eyebrows (10 points)

Eyebrow position encodes **questions** (raised = yes/no question), **conditionals** (raised), and **negation** (furrowed).

| # | MP Face Index | Flattened Index | Position | Side |
|:---:|:---:|:---:|:---|:---|
| 9 | 336 | 369 | Inner brow edge (near nose bridge) | Left |
| 10 | 296 | 329 | Inner brow | Left |
| 11 | 334 | 367 | Mid brow | Left |
| 12 | 293 | 326 | Mid-outer brow | Left |
| 13 | 300 | 333 | Outer brow (temple side) | Left |
| 14 | 107 | 140 | Inner brow edge (near nose bridge) | Right |
| 15 | 66 | 99 | Inner brow | Right |
| 16 | 105 | 138 | Mid brow | Right |
| 17 | 63 | 96 | Mid-outer brow | Right |
| 18 | 70 | 103 | Outer brow (temple side) | Right |

#### 3.2.2 Eyes (8 points)

Eye aperture (squinting/widening) conveys **adverbs** and **intensity**.

| # | MP Face Index | Flattened Index | Position | Side |
|:---:|:---:|:---:|:---|:---|
| 19 | 362 | 395 | Inner corner (medial canthus) | Left |
| 20 | 263 | 296 | Outer corner (lateral canthus) | Left |
| 21 | 386 | 419 | Upper eyelid center | Left |
| 22 | 374 | 407 | Lower eyelid center | Left |
| 23 | 33 | 66 | Inner corner (medial canthus) | Right |
| 24 | 133 | 166 | Outer corner (lateral canthus) | Right |
| 25 | 159 | 192 | Upper eyelid center | Right |
| 26 | 145 | 178 | Lower eyelid center | Right |

#### 3.2.3 Lips (14 points)

Lip shape encodes **mouthing** (English word approximation), **puffed cheeks**, and grammatical mouth morphemes.

| # | MP Face Index | Flattened Index | Position |
|:---:|:---:|:---:|:---|
| 27 | 61 | 94 | Left mouth corner |
| 28 | 291 | 324 | Right mouth corner |
| 29 | 37 | 70 | Upper lip, right of center |
| 30 | 0 | 33 | Upper lip, center (cupid's bow) |
| 31 | 267 | 300 | Upper lip, left of center |
| 32 | 40 | 73 | Upper lip, right mid |
| 33 | 270 | 303 | Upper lip, left mid |
| 34 | 17 | 50 | Lower lip, center |
| 35 | 84 | 117 | Lower lip, right curve |
| 36 | 314 | 347 | Lower lip, left inner curve |
| 37 | 181 | 214 | Lower lip, left curve |
| 38 | 405 | 438 | Lower lip, right inner curve |
| 39 | 146 | 179 | Right mid-lateral (between corner and center) |
| 40 | 375 | 408 | Left mid-lateral (between corner and center) |

#### 3.2.4 Face Oval (4 points)

Face boundary landmarks for **head tilt/nod** detection and spatial reference.

| # | MP Face Index | Flattened Index | Position |
|:---:|:---:|:---:|:---|
| 41 | 152 | 185 | Chin bottom center |
| 42 | 10 | 43 | Forehead top center |
| 43 | 234 | 267 | Left cheek (jaw line) |
| 44 | 454 | 487 | Right cheek (jaw line) |

---

### 3.3 Left Hand Landmarks (21 selected — ALL)

All 21 landmarks are selected because **handshape is the primary carrier of meaning in ASL**. Each sign has a specific handshape, and finger positions must be fully captured.

| # | MP Hand Index | Flattened Index | Anatomical Name |
|:---:|:---:|:---:|:---|
| 45 | 0 | 501 | Wrist |
| 46 | 1 | 502 | Thumb CMC (carpometacarpal joint, base) |
| 47 | 2 | 503 | Thumb MCP (metacarpophalangeal joint) |
| 48 | 3 | 504 | Thumb IP (interphalangeal joint) |
| 49 | 4 | 505 | Thumb tip |
| 50 | 5 | 506 | Index finger MCP (knuckle) |
| 51 | 6 | 507 | Index finger PIP (proximal interphalangeal) |
| 52 | 7 | 508 | Index finger DIP (distal interphalangeal) |
| 53 | 8 | 509 | Index finger tip |
| 54 | 9 | 510 | Middle finger MCP (knuckle) |
| 55 | 10 | 511 | Middle finger PIP |
| 56 | 11 | 512 | Middle finger DIP |
| 57 | 12 | 513 | Middle finger tip |
| 58 | 13 | 514 | Ring finger MCP (knuckle) |
| 59 | 14 | 515 | Ring finger PIP |
| 60 | 15 | 516 | Ring finger DIP |
| 61 | 16 | 517 | Ring finger tip |
| 62 | 17 | 518 | Pinky MCP (knuckle) |
| 63 | 18 | 519 | Pinky PIP |
| 64 | 19 | 520 | Pinky DIP |
| 65 | 20 | 521 | Pinky tip |

---

### 3.4 Right Hand Landmarks (21 selected — ALL)

Identical structure to left hand. Right hand is the **dominant hand** for most right-handed signers.

| # | MP Hand Index | Flattened Index | Anatomical Name |
|:---:|:---:|:---:|:---|
| 66 | 0 | 522 | Wrist |
| 67 | 1 | 523 | Thumb CMC (base) |
| 68 | 2 | 524 | Thumb MCP |
| 69 | 3 | 525 | Thumb IP |
| 70 | 4 | 526 | Thumb tip |
| 71 | 5 | 527 | Index finger MCP (knuckle) |
| 72 | 6 | 528 | Index finger PIP |
| 73 | 7 | 529 | Index finger DIP |
| 74 | 8 | 530 | Index finger tip |
| 75 | 9 | 531 | Middle finger MCP (knuckle) |
| 76 | 10 | 532 | Middle finger PIP |
| 77 | 11 | 533 | Middle finger DIP |
| 78 | 12 | 534 | Middle finger tip |
| 79 | 13 | 535 | Ring finger MCP (knuckle) |
| 80 | 14 | 536 | Ring finger PIP |
| 81 | 15 | 537 | Ring finger DIP |
| 82 | 16 | 538 | Ring finger tip |
| 83 | 17 | 539 | Pinky MCP (knuckle) |
| 84 | 18 | 540 | Pinky PIP |
| 85 | 19 | 541 | Pinky DIP |
| 86 | 20 | 542 | Pinky tip |

---

### 3.5 Summary Table

| Group | Selected | Total Available | Selection Rationale |
|:---|:---:|:---:|:---|
| Pose | 8 | 33 | Upper body only — arms frame the signing space |
| Face (Brows) | 10 | 468 | Grammatical markers: questions, conditionals, negation |
| Face (Eyes) | 8 | — | Adverbs, intensity, eye gaze |
| Face (Lips) | 14 | — | Mouthing, mouth morphemes |
| Face (Oval) | 4 | — | Head tilt/nod, spatial reference |
| Left Hand | 21 | 21 | Full handshape — primary meaning carrier |
| Right Hand | 21 | 21 | Full handshape — dominant hand |
| **Total** | **86** | **543** | **15.8% of all landmarks** |

---

## 4. Analysis Results

### Hand Detection Rates

| Dataset | Left Hand | Right Hand |
|:---|:---:|:---:|
| How2Sign (30 videos, 77K frames) | **87.1%** | **88.3%** |
| ASL Citizen (100 videos, 8.9K frames) | **27.1%** | **38.0%** |

> [!NOTE]
> ASL Citizen's low rate is expected — short single-sign clips where signer starts/ends with hands at sides. **Recommendation**: Zero-fill empty hands (not forward-fill) to avoid "floating hand" artifacts.

### Gloss Vocabulary

| Metric | How2Sign | ASL Citizen |
|:---|:---:|:---:|
| Total entries | 32,906 sentences | 83,399 single signs |
| Unique glosses | 16,918 tokens | 2,731 labels |
| Overlap | 1,406 shared (51.5% of ASL Citizen) ||

Both datasets use uppercase glosses. A SmolLM/BPE tokenizer handles both naturally.

---

## 5. Analysis Scripts

Located in `scripts/data_analysis/`:

| Script | Purpose |
|:---|:---|
| `inspect_keypoints.py` | Landmark counts, detection rates, frame stats |
| `analyze_glosses.py` | Vocabulary analysis, overlap, normalization |

---

## 6. Archived Data

| Path | Contents | Status |
|:---|:---|:---|
| `data/processed_data2/` | V3 pre-flattened 1147-dim features (from `tools/asl-data-processing`) | Preserved as archive |
