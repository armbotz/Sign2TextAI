# Iteration notes (temporary)

Date: 2025-10-18

Purpose
-------
This temporary file collects the important context, decisions, fixes and quick run commands from our interactive iteration work on the `tools/asl-pipeline` package. Keep it for quick reference during development; it's not intended as a long-term doc.

Iterations completed
--------------------
- Iteration 1 — repo scaffold
  - Created monorepo scaffold: `apps/`, `packages/`, `tools/`, `data/`, etc.
  - Added `tools/asl-pipeline/libs/asl_pipeline` package with placeholder modules and `pyproject.toml`.

- Iteration 2 — pipeline bootstrap
  - Implemented `config.load_config` with YAML loading, templating, defaults and `effective_parallelism()` = max(1, cpu_count()-4).
  - Paths behaviour: `paths.out_dir` preserved from YAML and `paths.out_dir_resolved` added (absolute, resolved relative to `tools/asl-pipeline`).
  - Implemented CLI `inspect-config` and logging util `get_logger` (verbosity: quiet|info|debug).
  - Added dependencies list to `tools/asl-pipeline/pyproject.toml` (mediapipe, opencv-python, numpy, pandas, pyarrow, tqdm, pyyaml, decord/pyav/polars optional markers).

- Iteration 3 — video I/O
  - Implemented `video_io.probe_video` with small JSON cache (temp dir), `VideoReader` supporting `target_fps` and `max_width`, and `read_window()`.
  - Added `utils/timeit.py` (simple decorator).
  - CLI `peek-video` added to probe video and print first ~10 timestamps.

- Iteration 4 — mp_runner & viz
  - Implemented `mp_runner.init_models` (MediaPipe Hands/FaceMesh/Pose) and `run_on_frames` that returns per-frame dicts with pose, left/right hands, face, presence flags and confidences. Always provides `left_hand` and `right_hand` arrays (NaNs when absent).
  - Implemented `viz.draw_landmarks` and `viz.write_overlay_video` to render landmarks and write an MP4 overlay.
  - CLI `smoke-mp` added to run a quick MediaPipe overlay pass (writes to `data/keypoints/overlays/<basename>_overlay.mp4`). Added speed options `--target-fps`, `--max-width`, and `--max-frames` to speed debugging.

Next iteration (pending)
------------------------
- Iteration 5
  - (Number only — no instructions provided yet.)

Important bug fixes and code decisions
-------------------------------------
- YAML parsing and templating
  - Fixed `configs/how2sign_val.yaml` indentation (tabs -> spaces) to avoid YAML parser errors.
  - `load_config` templates `{split}` in `paths.videos_glob` and resolves the glob against `data_root` (resolved relative to `tools/asl-pipeline`). It also stores `videos_list` and `videos_count`.

- Parallelism
  - `effective_parallelism()` uses `multiprocessing.cpu_count()` with `max(1, cpu - 4)` to reserve some CPUs for other tasks.

- Video I/O
  - `probe_video` caches results by file mtime+size in OS temp dir to speed repeated probes.
  - `VideoReader` supports basic up/down sampling for `target_fps` (skip/duplicate strategy) and `max_width` resizing.
  - `read_window(start_s, end_s)` yields frames falling in that timestamp window.

- MediaPipe runner
  - `init_models()` sets up `mediapipe.solutions.hands`, `face_mesh`, and `pose` with configurable thresholds.
  - `run_on_frames()` returns consistent frame dicts. Missing hands are represented as `np.full((21,3), np.nan)` to preserve shape and slot semantics.

- Visualization and writer
  - `draw_landmarks()` handles variable landmark shapes (2/3/4 dims) and skips NaN points. Coordinates are clamped to image bounds.
  - `write_overlay_video()` was reimplemented to stream-process frames (run MP per frame, draw and write immediately) to avoid re-reading frames and to reduce memory/time.

CLI quick reference (PowerShell)
------------------------------
- Inspect config (show counts and parallelism):
  python -m libs.asl_pipeline.cli inspect-config --config configs/how2sign_val.yaml

- Peek a video (probe and first timestamps):
  python -m libs.asl_pipeline.cli peek-video --video "<path-to-video>" --target-fps 25 --max-width 1280

- Smoke MediaPipe overlay (fast mode — downsample and resize):
  python -m libs.asl_pipeline.cli smoke-mp --video "<path>" --max-frames 10 --target-fps 10 --max-width 640

- Full overlay (slower; no downsample):
  python -m libs.asl_pipeline.cli smoke-mp --video "<path>"

Where outputs appear
---------------------
- Overlays go to: `data/keypoints/overlays/<basename>_overlay.mp4` (repo root `data` folder).

Dependencies and environment notes
---------------------------------
- Key Python deps (declared in `tools/asl-pipeline/pyproject.toml`): mediapipe, opencv-python, numpy, pandas, pyarrow, tqdm, pyyaml, (decord, pyav, polars optional).
- MediaPipe/TensorFlow logs are verbose on init (expected). The code uses CPU TFLite delegate if available.
- For speed: use `--target-fps` and `--max-width`; consider chunked/parallel processing or GPU acceleration if you need throughput.

Troubleshooting
---------------
- If YAML fails to parse, check for tabs and replace with spaces.
- If `mediapipe` import fails, install `mediapipe` in the environment (note system compatibility and TF deps).
- If overlays contain no landmarks for hands/face on some frames, it may be due to occlusion, camera angle, or low detection confidence.

Notes for future iterations
--------------------------
- Iteration 5: schema / manifest / segments (waiting for your instructions).
- Iteration 8: consider parallel/chunked runner using process pool; be careful with MediaPipe object lifetimes and per-process initialization.

Saved artifacts
---------------
- Temporary notes: this file `tools/asl-pipeline/TEMP_iteration_notes.md` (you asked for a temp file)

If you want me to persist this into a permanent README or move into `docs/`, say so and I will create a formatted version.
