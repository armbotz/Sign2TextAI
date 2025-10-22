import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Prefer workspace 'libs' package under tools/asl-pipeline so we use the local
# implementations instead of an installed package in the venv. Insert the
# tools/asl-pipeline directory at the front of sys.path before importing local libs.
tools_pkg_dir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(tools_pkg_dir))

# local libs (now imported after adjusting sys.path)
from libs.asl_pipeline.video_io import VideoReader
from libs.asl_pipeline.mp_runner import init_models, run_on_frames
from libs.asl_pipeline.postproc import pack_frame_row
from libs.asl_pipeline.writers import FrameWriter
from libs.asl_pipeline.viz import draw_landmarks


def reconstruct_landmark(df_row, prefix, length):
    xs = df_row.get(f"{prefix}_x")
    ys = df_row.get(f"{prefix}_y")
    zs = df_row.get(f"{prefix}_z")
    if xs is None or ys is None or zs is None:
        return np.full((length, 3), np.nan)
    xs = list(xs)
    ys = list(ys)
    zs = list(zs)
    arr = np.vstack([xs, ys, zs]).T
    return arr


def run_extract_and_write_parquet(video_p: Path, start_s: float, end_s: float, target_fps: float = None, max_width: int = 0, split: str = 'val') -> Path:
    # run MP and write frames parquet (one table frames_<split>.parquet)
    reader = VideoReader(str(video_p), target_fps=target_fps, max_width=max_width)
    window_iter = reader.read_window(start_s, end_s)
    ctx = init_models({})

    results = run_on_frames(window_iter, ctx, {})

    repo_root = Path(__file__).resolve().parents[3]
    frames_out_dir = repo_root / 'data' / 'keypoints' / 'frames'
    sequences_path = repo_root / 'data' / 'keypoints' / 'sequences.parquet'
    fw = FrameWriter(str(frames_out_dir))

    # --- Cleanup: remove existing val parquet files and sequences parquet so we start fresh
    # Remove any frames files for this split (frames_val*.parquet)
    if frames_out_dir.exists():
        for p in frames_out_dir.glob('frames_val*.parquet'):
            try:
                p.unlink()
            except Exception:
                pass
    # Remove sequences parquet if present
    try:
        if sequences_path.exists():
            sequences_path.unlink()
    except Exception:
        pass

    video_name = video_p.stem
    seq_row = None
    table_name = f"frames_{split}"
    for i, fr in enumerate(results):
        meta = {
            'split': split,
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
        fw.write_frame(table_name, row)
        if seq_row is None:
            seq_row = {'split': split, 'video_name': video_name, 'video_id': video_name,
                       'sentence_id': '', 'segment_idx': 0, 'start_s': start_s, 'end_s': end_s,
                       'norm': 'image'}
    if seq_row is not None:
        # Append sequence row directly using pandas to avoid relying on an installed
        # SequenceWriter implementation (which may differ between workspace and venv).
        seq_p = sequences_path
        df_seq = pd.DataFrame([seq_row])
        if seq_p.exists():
            existing = pd.read_parquet(seq_p)
            out_seq = pd.concat([existing, df_seq], ignore_index=True)
        else:
            out_seq = df_seq
        out_seq.to_parquet(seq_p, index=False)

    return frames_out_dir / f"{table_name}.parquet"


def overlay_from_parquet(video_p: Path, frames_parquet: Path, start_s: float, end_s: float, target_fps: float = None, max_width: int = 0) -> Path:
    # read parquet and overlay landmarks onto the video window, write mp4
    df = pd.read_parquet(frames_parquet)
    # map video_frame_idx -> row
    idx_map = {int(r['video_frame_idx']): r for _, r in df.iterrows()}

    reader = VideoReader(str(video_p), target_fps=target_fps, max_width=max_width)
    out_dir = Path(r"G:/PythonProjects/_for_classes/Sign2TextAI/data/keypoints/overlays_from_parquet")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_p.stem}_overlay_from_parquet.mp4"
    # remove existing overlay if present (start fresh)
    try:
        if out_path.exists():
            out_path.unlink()
    except Exception:
        pass

    # lazy VideoWriter
    import cv2
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = None

    written = 0
    for idx, ts, frame in reader.read_window(start_s, end_s):
        row = idx_map.get(int(idx))
        # reconstruct frame_result in same shape expected by draw_landmarks
        frame_result = {}
        if row is None:
            # no landmarks for this frame
            frame_result = {'frame_idx': idx, 'ts': ts, 'pose': None, 'left_hand': None, 'right_hand': None, 'face': None,
                            'left_present': False, 'right_present': False, 'pose_present': False, 'face_present': False,
                            'left_conf': 0.0, 'right_conf': 0.0}
        else:
            face_k = len(row['face_x']) if row.get('face_x') is not None else 0
            frame_result = {
                'frame_idx': int(row['video_frame_idx']),
                'ts': float(row['ts_video_s']),
                'pose': reconstruct_landmark(row, 'pose', 33),
                'left_hand': reconstruct_landmark(row, 'lh', 21),
                'right_hand': reconstruct_landmark(row, 'rh', 21),
                'face': reconstruct_landmark(row, 'face', face_k),
                'left_present': bool(row.get('lh_present', False)),
                'right_present': bool(row.get('rh_present', False)),
                'pose_present': bool(row.get('pose_present', False)),
                'face_present': bool(row.get('face_present', False)),
                'left_conf': float(row.get('lh_score', 0.0) or 0.0),
                'right_conf': float(row.get('rh_score', 0.0) or 0.0),
            }

        # init writer lazily
        if out is None:
            h, w = frame.shape[:2]
            fps = target_fps or reader.src_fps or 25
            out = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        over = draw_landmarks(frame, frame_result, {})
        out.write(over.astype('uint8'))
        written += 1

    if out is not None:
        out.release()

    return out_path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--start', required=True, type=float)
    parser.add_argument('--end', required=True, type=float)
    parser.add_argument('--target-fps', type=float, default=None)
    parser.add_argument('--max-width', type=int, default=0)
    args = parser.parse_args()

    video_p = Path(args.video)
    frames_parquet = run_extract_and_write_parquet(video_p, args.start, args.end, args.target_fps, args.max_width)
    print('Wrote frames parquet:', frames_parquet)
    out_video = overlay_from_parquet(video_p, frames_parquet, args.start, args.end, args.target_fps, args.max_width)
    print('Wrote overlay from parquet to:', out_video)


if __name__ == '__main__':
    sys.exit(main())
