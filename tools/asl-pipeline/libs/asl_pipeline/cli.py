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
from .mp_runner import init_models
from .viz import write_overlay_video
from .manifest import build_manifest, save_manifest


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
    sm.set_defaults(func=_cmd_smoke_mp)

    bm = sub.add_parser("build-manifest", help="Build manifest CSV from label CSV according to config")
    bm.add_argument("--config", required=True, help="Path to YAML config")
    bm.add_argument("--out", required=True, help="Output manifest CSV path")
    bm.set_defaults(func=_cmd_build_manifest)

    args = parser.parse_args(argv)
    if not hasattr(args, "func"):
        parser.print_help()
        return 1
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())