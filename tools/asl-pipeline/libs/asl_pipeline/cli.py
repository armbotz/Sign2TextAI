"""CLI entrypoints for asl_pipeline.

Commands:
  inspect-config --config <path>
"""
from __future__ import annotations

import argparse
from pathlib import Path
from .config import load_config
from .utils.logging import get_logger
from .video_io import probe_video, VideoReader
import pandas as pd
from .mp_runner import init_models, run_on_frames
from .viz import write_overlay_video
from .manifest import build_manifest, save_manifest
from .postproc import pack_frame_row
from .writers import FrameWriter, SequenceWriter
from .schema import frame_row_schema
from .processors import run_manifest


def _cmd_inspect_config(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    logger.info("Loading config: %s", args.config)
    cfg = load_config(args.config)
    logger.info("Effective parallelism: %d", cfg.runtime.get("parallelism"))

    videos_count = cfg.paths.get("videos_count") if cfg.paths else None
    if videos_count is None and cfg.paths.get("videos_list") is not None:
        videos_count = len(cfg.paths.get("videos_list"))

    print("Config summary")
    print("--------------")
    print(f"data_root: {cfg.data_root}")
    print(f"out_dir: {cfg.paths.get('out_dir')}")
    print(f"videos_glob: {cfg.paths.get('videos_glob')}")
    print(f"videos_count: {videos_count}")
    print(f"effective_parallelism: {cfg.runtime.get('parallelism')}")
    return 0


def _cmd_peek_video(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    logger.info("Probing video: %s", args.video)
    w, h, fps, n = probe_video(args.video)
    print("Probe result")
    print("------------")
    print(f"path: {args.video}")
    print(f"width: {w}")
    print(f"height: {h}")
    print(f"fps_src: {fps}")
    print(f"n_frames_est: {n}")

    reader = VideoReader(args.video, target_fps=args.target_fps, max_width=args.max_width)
    print("First timestamps (up to 10):")
    for i, (idx, ts, _) in enumerate(reader):
        print(f"{i:2d}: frame_idx={idx} ts={ts:.4f}")
        if i >= 9:
            break
    return 0


def _cmd_smoke_mp(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    cfg = {
        "min_hand": args.min_hand,
        "min_face": args.min_face,
        "min_pose": args.min_pose,
    }
    logger.info("Initializing MediaPipe models")
    ctx = init_models(cfg)

    # prepare reader
    reader = VideoReader(args.video, target_fps=args.target_fps, max_width=args.max_width)

    # Optional quick logging of normalized coordinates for first N frames
    if getattr(args, "log_xy", False):
        n_log = max(1, int(getattr(args, "log_frames", 5)))
        logger.info("Collecting %d frames for XY min/max logging", n_log)
        # We'll use the reader to get frames; run_on_frames returns normalized coords preserved
        small_iter = []
        for i, (idx, ts, frame) in enumerate(reader):
            small_iter.append((idx, ts, frame))
            if i + 1 >= n_log:
                break

        frame_results = run_on_frames(iter(small_iter), ctx, cfg)

        def _minmax(arr):
            import numpy as _np
            if arr is None:
                return (None, None)
            a = _np.array(arr)
            if a.size == 0:
                return (None, None)
            xs = a[..., 0]
            ys = a[..., 1]
            # ignore NaNs
            xs = xs[_np.isfinite(xs)]
            ys = ys[_np.isfinite(ys)]
            if xs.size == 0 or ys.size == 0:
                return (None, None)
            return (float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max()))

        print("Per-frame landmark min/max (x_min,x_max,y_min,y_max) — normalized coords expected in [0,1]")
        for fr in frame_results:
            print(f"frame {fr['frame_idx']} ts={fr['ts']:.3f}")
            for k in ("pose", "left_hand", "right_hand", "face"):
                mnmx = _minmax(fr.get(k))
                print(f"  {k}: {mnmx}")
        # after consuming initial frames from reader, we need a fresh reader for overlays
        reader = VideoReader(args.video, target_fps=args.target_fps, max_width=args.max_width)

    # output path
    # resolve repo root (cli.py is at tools/asl-pipeline/libs/asl_pipeline/cli.py)
    repo_root = Path(__file__).resolve().parents[4]
    out_dir = (repo_root / 'data' / 'keypoints' / 'overlays')
    out_dir.mkdir(parents=True, exist_ok=True)
    base = Path(args.video).stem
    out_path = out_dir / f"{base}_overlay.mp4"

    logger.info("Writing overlay to %s", out_path)
    write_overlay_video(reader, ctx, {}, out_path, max_frames=args.max_frames)
    print("Wrote:", out_path)
    return 0


def _cmd_build_manifest(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    logger.info("Loading config: %s", args.config)
    cfg = load_config(args.config)

    labels_rel = cfg.paths.get('labels_csv')
    data_root = cfg.data_root
    manifest_df = build_manifest(cfg.split, data_root, labels_rel)
    out_p = Path(args.out).resolve()
    save_manifest(manifest_df, str(out_p))
    print('Wrote manifest:', out_p)
    return 0


def _cmd_process_manifest(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        logger.error("Manifest not found: %s", manifest_path)
        return 2
    manifest_df = pd.read_csv(manifest_path)

    out_base = args.out_base if args.out_base else cfg.paths.get('out_dir_resolved')

    results = run_manifest(manifest_df, cfg, out_base, limit_videos=args.limit_videos,
                           limit_segments_per_video=args.limit_segments_per_video, resume=args.resume)
    print("Processed manifest. Results per video:", results)
    return 0


def _cmd_extract_one(args: argparse.Namespace) -> int:
    logger = get_logger("asl_pipeline.cli", args.verbosity)
    cfg = load_config(args.config)

    # prepare reader for window
    reader = VideoReader(args.video, target_fps=args.target_fps, max_width=args.max_width)
    # read window
    start_s = float(args.start)
    end_s = float(args.end)
    window_iter = reader.read_window(start_s, end_s)

    logger.info("Initializing MediaPipe models")
    ctx = init_models({})

    # run MP on frames in window
    results = run_on_frames(window_iter, ctx, {})

    # prepare writers
    repo_root = Path(__file__).resolve().parents[4]
    frames_out_dir = repo_root / 'data' / 'keypoints' / 'frames'
    sequences_path = repo_root / 'data' / 'keypoints' / 'sequences.parquet'
    fw = FrameWriter(str(frames_out_dir))
    sw = SequenceWriter(str(sequences_path))

    # pack and write frames
    video_name = Path(args.video).stem
    seq_row = None
    for i, fr in enumerate(results):
        meta = {
            'split': cfg.split,
            'video_name': video_name,
            'video_id': video_name,
            'sentence_id': '',
            'segment_idx': 0,
            'video_frame_idx': int(fr['frame_idx']),
            'segment_frame_idx': i,
            'ts_video_s': float(fr['ts']),
            'ts_segment_s': float(fr['ts']) - start_s,
            'width': getattr(reader, 'width', None),
            'height': getattr(reader, 'height', None),
            'fps_used': reader.target_fps or reader.src_fps,
        }
        row = pack_frame_row(fr, meta)
        # table name per-video
        table_name = f"frames_{cfg.split}"
        p = fw.write_frame(table_name, row)
        if p:
            logger.info("Wrote frame parquet row to %s", p)
        else:
            logger.debug("Buffered frame row for split=%s video=%s", cfg.split, video_name)
        # capture a sequence row from first frame
        if seq_row is None:
            seq_row = {'split': cfg.split, 'video_name': video_name, 'video_id': video_name,
                       'sentence_id': '', 'segment_idx': 0, 'start_s': start_s, 'end_s': end_s,
                       'norm': 'image'}

    # flush any buffered frames to disk
    fw.close()

    if seq_row is not None:
        s_p = sw.append_sequence(seq_row)
        logger.info("Appended sequence row to %s", s_p)

    print("Extract-one complete. Frames written under:", frames_out_dir)
    if seq_row is not None:
        print("Sequence file:", s_p)
    else:
        print("No sequence row written")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="asl-pipeline")
    parser.add_argument("--verbosity", choices=["quiet", "info", "debug"], default="info")
    sub = parser.add_subparsers(dest="cmd")

    p = sub.add_parser("inspect-config", help="Load and show summary of a config file")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.set_defaults(func=_cmd_inspect_config)

    pv = sub.add_parser("peek-video", help="Probe a video and print first timestamps")
    pv.add_argument("--video", required=True, help="Path to video file")
    pv.add_argument("--target-fps", type=float, default=None, help="Target FPS (optional)")
    pv.add_argument("--max-width", type=int, default=0, help="Max width for resizing (optional)")
    pv.set_defaults(func=_cmd_peek_video)

    sm = sub.add_parser("smoke-mp", help="Run mediapipe smoke test and write overlay mp4")
    sm.add_argument("--video", required=True, help="Path to video file")
    sm.add_argument("--min-hand", type=float, default=0.5)
    sm.add_argument("--min-face", type=float, default=0.5)
    sm.add_argument("--min-pose", type=float, default=0.5)
    sm.add_argument("--max-frames", type=int, default=None, help="Limit frames to process (for test)")
    sm.add_argument("--target-fps", type=float, default=None, help="Downsample to a target fps to speed up processing")
    sm.add_argument("--max-width", type=int, default=0, help="Resize frames to max width to speed up processing")
    sm.add_argument("--log-xy", action="store_true", help="Log min/max x,y of landmarks for first N frames (sanity)")
    sm.add_argument("--log-frames", type=int, default=5, help="Number of frames to log when --log-xy is set")
    sm.set_defaults(func=_cmd_smoke_mp)

    ex = sub.add_parser("extract-one", help="Extract one short window, run MP, and write parquet frames+sequence")
    ex.add_argument("--config", required=True, help="Path to YAML config")
    ex.add_argument("--video", required=True, help="Path to video file")
    ex.add_argument("--start", required=True, help="Start time (s)")
    ex.add_argument("--end", required=True, help="End time (s)")
    ex.add_argument("--target-fps", type=float, default=None, help="Target FPS (optional)")
    ex.add_argument("--max-width", type=int, default=0, help="Resize frames to max width (optional)")
    ex.set_defaults(func=_cmd_extract_one)

    bm = sub.add_parser("build-manifest", help="Build manifest CSV from label CSV according to config")
    bm.add_argument("--config", required=True, help="Path to YAML config")
    bm.add_argument("--out", required=True, help="Output manifest CSV path")
    bm.set_defaults(func=_cmd_build_manifest)

    pm = sub.add_parser("process-manifest", help="Process manifest rows by video (parallel)")
    pm.add_argument("--config", required=True, help="Path to YAML config")
    pm.add_argument("--manifest", required=True, help="Path to manifest CSV")
    pm.add_argument("--out-base", required=False, help="Base output dir for keypoints (optional)")
    pm.add_argument("--limit-videos", type=int, default=None)
    pm.add_argument("--limit-segments-per-video", type=int, default=None)
    pm.add_argument("--resume", action="store_true", help="Resume: skip DONE manifest rows and retry FAILED")
    pm.set_defaults(func=_cmd_process_manifest)


    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())