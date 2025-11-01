This document explains how to set up a clean Python environment, install the
project dependencies (including MediaPipe), run a quick smoke test that
produces an overlay video, create a resumable manifest from the label CSV,
run a small 5-video test, and then run the full validation processing.

Keep this file handy — it contains the exact commands needed on Windows
and Linux so anyone can reproduce your environment and run the pipeline.

## Prerequisites

- Recommended Python: 3.11 (many binary packages including MediaPipe have
	stable wheels for 3.11). If you must use a different Python, consider
	using Conda/Miniforge which often provides compatible binary packages.
- Git and a terminal (PowerShell on Windows, bash on Linux/macOS).
- Enough disk space for video data and generated keypoints/parquet files.

## Quick overview of steps

1. Create and activate a virtual environment (Windows / Linux examples).
2. Install the package and dependencies (this will install MediaPipe — it is
	 required for MediaPipe-based extraction).
3. Run a smoke test on a single video to confirm overlays are generated.
4. Build the manifest CSV from the labels YAML.
5. Run a small 5-video test run.
6. Run the full validation run.

---

## 1) Create & activate a virtual environment

Windows (PowerShell):

```powershell
# optional: if PowerShell blocks scripts, temporarily allow running for this session
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# create venv with Python 3.11 explicitly (adjust path to python if needed)
python -3.11 -m venv .venv

# activate
.\.venv\Scripts\Activate.ps1
```

Linux / macOS (bash):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

If `python -3.11` or `python3.11` is not available, install Python 3.11 on your
system (or use Conda/Miniforge: `conda create -n asl-py311 python=3.11 -y`).

## 2) Install dependencies (MediaPipe is required)

From the `tools/asl-pipeline` folder:

```powershell
cd tools/asl-pipeline
pip install -U pip build
# This will install all required dependencies including MediaPipe.
pip install -e .
```

Notes:
- Installing `mediapipe` requires a compatible Python/OS. If pip fails to
	find a matching mediapipe wheel for your environment, use a Python 3.11
	runtime or create a conda environment where binary packages are available.
- If you prefer conda:

```bash
conda create -n asl-py311 python=3.11 -y
conda activate asl-py311
pip install -U pip build
pip install -e .
```

## 3) Smoke test: run MediaPipe on one video and write an overlay

Use the bundled CLI module. Replace the video path below with any test MP4.

PowerShell example:

```powershell
python -m asl_pipeline.cli smoke-mp --video "C:\path\to\video.mp4" --max-frames 300
```

Bash example:

```bash
python -m asl_pipeline.cli smoke-mp --video "/path/to/video.mp4" --max-frames 300
```

Expected result: an overlay MP4 is written to `data/keypoints/overlays/` and
the CLI prints the output path. This confirms MediaPipe models initialize and
the basic pipeline works on a single file.

## 4) Build the manifest CSV from labels YAML

The repository ships example configs in `configs/` (e.g. `how2sign_val.yaml`).
The manifest builder reads the labels CSV referenced in the YAML and produces
a CSV manifest (with `status` and `video_path`) that the processing step
consumes and updates as it runs.

Run (from repo root or `tools/asl-pipeline`):

```powershell
cd tools/asl-pipeline
python -m asl_pipeline.cli build-manifest --config configs/how2sign_val.yaml --out ../../data/keypoints/manifests/manifest_val.csv
```

If you use a different split (train/test/val), use the matching config YAML
or copy and edit `configs/how2sign_val.yaml` and set `split: train` or
`split: test`.

## 5) Test run (5 videos, 1 segment each)

This is a fast smoke of the processing pipeline; it processes only a small
subset and helps catch environment/codec errors before the full run.

```powershell
python -m asl_pipeline.cli process-manifest --config configs/how2sign_val.yaml --manifest ../../data/keypoints/manifests/manifest_val.csv --limit-videos 5 --limit-segments-per-video 1
```

Notes:
- Output will be written under the configured `out_dir` (by default
	`data/keypoints`) and includes `frames/`, `sequences/`, `manifests/`, and
	`failures/` subfolders.
- The manifest CSV is updated with `status` values `DONE` or `FAILED` as
	processing completes.

## 6) Full validation run

Once the test run succeeds, run the full manifest processing:

```powershell
python -m asl_pipeline.cli process-manifest --config configs/how2sign_val.yaml --manifest ../../data/keypoints/manifests/manifest_val.csv
```

Use `--resume` to skip rows already marked `DONE` (useful if the run was
interrupted):

```powershell
python -m asl_pipeline.cli process-manifest --config configs/how2sign_val.yaml --manifest ../../data/keypoints/manifests/manifest_val.csv --resume
```

You can also override the default output base directory:

```powershell
python -m asl_pipeline.cli process-manifest --config configs/how2sign_val.yaml --manifest ../../data/keypoints/manifests/manifest_val.csv --out-base C:\tmp\asl-out
```

## Configuring the YAML files

Configs live in `tools/asl-pipeline/configs/` and are plain YAML. A minimal
example (see `how2sign_val.yaml` in the repo):

```yaml
data_root: "../../data/How2Sign"
split: "val"                # one of: train, val, test
paths:
	videos_glob: "{split}_raw_videos/raw_videos/*.mp4"
	labels_csv: "{split}_raw_videos/how2sign_realigned_{split}.csv"
	out_dir: "../../data/keypoints"
runtime:
	workers: "cpu_minus_4"     # or set parallelism below
verbosity: "info"
```

Key fields and how to adapt them:
- `data_root`: base path where your dataset lives (can be relative to
	`tools/asl-pipeline` or absolute).
- `split`: logical dataset split used to template paths (train/val/test).
- `paths.videos_glob`: glob pattern (supports `{split}`) used to locate raw
	video files under `data_root`. The manifest builder will expand the glob
	and record `video_path` for each label row.
- `paths.labels_csv`: path (relative to `data_root`) to your labels CSV for
	this split. The labels CSV must contain the columns:
	`VIDEO_NAME`, `START_REALIGNED`, `END_REALIGNED`, `SENTENCE`.
- `paths.out_dir`: where processed keypoints and manifests will be written.
- `runtime.parallelism` (optional): integer number of worker processes to
	use. If omitted, the code uses `max(1, cpu_count() - 4)`.

To run the same flow for `train` or `test`, create/duplicate the config YAML
and set `split: train` (or `test`) and ensure the corresponding label CSVs
and raw video folders exist under `data_root`.

## Outputs produced

- `<out_dir>/frames/split=<split>/video_name=<video>/part-*.parquet` —
	buffered frame-level parquet files (one or more per video partition).
- `<out_dir>/sequences/split=<split>/part-*.parquet` — per-video sequence
	metadata rows.
- `<out_dir>/manifests/manifest_<split>.csv` — the manifest used and its
	updated status values (PENDING/DONE/FAILED).
- `<out_dir>/failures/failures.parquet` — aggregated failure records.

## Troubleshooting

- If `pip install -e .` fails on `mediapipe`, confirm you are using Python
	3.11 or use a conda/miniforge environment. Example conda commands are
	shown above.
- If videos are not found by `build-manifest`, double-check `data_root` and
	`paths.videos_glob` in your YAML and verify the raw MP4 files exist.
- On Windows/OneDrive paths you may see file-locking or permission issues;
	consider copying the dataset to a local path (e.g., `C:\data\How2Sign`) for
	processing.

## Quick check-list

1. Create venv (or conda env) with Python 3.11.
2. Activate env.
3. From repo root: `cd tools/asl-pipeline` then `pip install -e .`.
4. Run smoke test: `python -m asl_pipeline.cli smoke-mp --video <path>`.
5. Build manifest: `build-manifest --config configs/how2sign_val.yaml --out ../../data/keypoints/manifests/manifest_val.csv`.
6. Test run (5 videos): `process-manifest --config ... --manifest ... --limit-videos 5 --limit-segments-per-video 1`.
7. Full run: `process-manifest --config ... --manifest ...` (optionally `--resume`).

---

