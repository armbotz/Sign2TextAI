from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import multiprocessing
import pandas as pd
from .config import load_config
from .video_io import VideoReader
from .mp_runner import init_models, run_on_frames
from .postproc import pack_frame_row
from .writers import FrameWriter, SequenceWriter, write_failure_record
import traceback
from .utils.logging import get_logger
from .manifest import update_status


def _process_single_segment(video_path: str, start_s: float, end_s: float, cfg: Dict[str, Any]):
    # Open video once per segment (called from process_video)
    reader = VideoReader(video_path, target_fps=cfg.get('target_fps'), max_width=cfg.get('max_width', 0))
    window = reader.read_window(start_s, end_s)
    ctx = init_models(cfg.get('mediapipe', {}))
    results = run_on_frames(window, ctx, cfg.get('mediapipe', {}))
    return list(results)


def process_video(video_group: pd.DataFrame, config: Any, out_base: str):
    """Process all segments for one video in a single video open.

    video_group: rows for a single video_name (manifest subset)
    config: Config object or mapping
    out_base: base output directory for keypoints
    """
    logger = get_logger('asl_pipeline.process_video', getattr(config, 'verbosity', 'info'))
    video_path = video_group['video_path'].iloc[0]
    video_name = video_group['VIDEO_NAME'].iloc[0]

    fw = FrameWriter(out_base)
    sw = SequenceWriter(out_base)

    # open video once
    target_fps = None
    max_width = 0
    if hasattr(config, 'paths') and isinstance(config.paths, dict):
        target_fps = config.paths.get('target_fps', None)
        max_width = config.paths.get('max_width', 0) or 0

    reader = VideoReader(video_path, target_fps=target_fps, max_width=max_width)

    ctx = init_models(config.mediapipe if hasattr(config, 'mediapipe') else {})

    for _, row in video_group.iterrows():
        start_s = float(row['start_s'])
        end_s = float(row['end_s'])
        row_id = int(row.get('id', -1))
        window_iter = reader.read_window(start_s, end_s)
        results = run_on_frames(window_iter, ctx, {})

        seq_row = None
        for i, fr in enumerate(results):
            meta = {
                'split': config.split,
                'video_name': video_name,
                'video_id': video_name,
                'sentence_id': row.get('sentence_text', ''),
                'segment_idx': int(row.get('id', 0)),
                'video_frame_idx': int(fr['frame_idx']),
                'segment_frame_idx': i,
                'ts_video_s': float(fr['ts']),
                'ts_segment_s': float(fr['ts']) - start_s,
                'width': getattr(reader, 'width', None),
                'height': getattr(reader, 'height', None),
                'fps_used': reader.target_fps or reader.src_fps,
            }
            r = pack_frame_row(fr, meta)
            fw.write_frame(f"frames_{config.split}", r)
            if seq_row is None:
                seq_row = {'split': config.split, 'video_name': video_name, 'video_id': video_name,
                           'sentence_id': row.get('sentence_text', ''), 'segment_idx': int(row.get('id', 0)),
                           'start_s': start_s, 'end_s': end_s, 'norm': 'image'}

        if seq_row is not None:
            s_p = sw.append_sequence(seq_row)
            # no manifest update here; run_manifest will update after successful video processing

    fw.close()
    return True


def safe_process_video(video_group: pd.DataFrame, config: Any, out_base: str):
    """Wrapper that calls process_video and captures exceptions, returning (ok, error_str)."""
    try:
        ok = process_video(video_group, config, out_base)
        return True, ''
    except Exception as e:
        tb = traceback.format_exc()
        return False, tb


def run_manifest(manifest_df: pd.DataFrame, config: Any, out_base: str, limit_videos: int = None, limit_segments_per_video: int = None, resume: bool = False):
    logger = get_logger('asl_pipeline.run_manifest', getattr(config, 'verbosity', 'info'))
    # group by video_name
    # respect config.limits if CLI args not provided
    if limit_videos is None:
        limit_videos = int(config.limits.get('videos') or 0) or None
    if limit_segments_per_video is None:
        limit_segments_per_video = int(config.limits.get('segments_per_video') or 0) or None

    # if resume=True, filter out manifest rows where status == DONE
    if resume:
        manifest_df = manifest_df[manifest_df['status'] != 'DONE']

    groups = manifest_df.groupby('VIDEO_NAME')
    video_groups = [g for _, g in groups]
    if limit_videos is not None:
        video_groups = video_groups[:limit_videos]

    parallel = config.runtime.get('parallelism', multiprocessing.cpu_count() - 4)
    parallel = max(1, int(parallel))
    logger.info('Running manifest with parallel=%d', parallel)


    # prepare args list for starmap: apply segment limit and build tuples
    args_list = []
    for g in video_groups:
        gg = g.head(limit_segments_per_video) if limit_segments_per_video is not None else g
        args_list.append((gg, config, out_base))

    results = []
    if parallel == 1:
        for gg, _, _ in args_list:
            ok, err = safe_process_video(gg, config, out_base)
            results.append(ok)
            if ok:
                for rid in gg['id'].tolist():
                    update_status(str(Path(out_base) / 'manifests' / f"manifest_{config.split}.csv"), int(rid), 'DONE')
            else:
                # record failure details
                failure_row = {
                    'split': config.split,
                    'video_name': gg['VIDEO_NAME'].iloc[0] if not gg.empty else None,
                    'ids': ','.join(map(str, gg['id'].tolist())),
                    'error': str(err),
                }
                try:
                    write_failure_record(out_base, failure_row)
                except Exception:
                    # non-fatal
                    pass
                for rid in gg['id'].tolist():
                    update_status(str(Path(out_base) / 'manifests' / f"manifest_{config.split}.csv"), int(rid), 'FAILED', error=str(err))
    else:
        with multiprocessing.Pool(parallel) as p:
            # use safe_process_video in pool so exceptions are captured and returned
            pool_results = p.starmap(safe_process_video, args_list)
            # zip with args_list so we reference the exact (possibly truncated) group that was processed
            for (ok, err), args in zip(pool_results, args_list):
                gg = args[0]
                results.append(ok)
                if ok:
                    for rid in gg['id'].tolist():
                        update_status(str(Path(out_base) / 'manifests' / f"manifest_{config.split}.csv"), int(rid), 'DONE')
                else:
                    failure_row = {
                        'split': config.split,
                        'video_name': gg['VIDEO_NAME'].iloc[0] if not gg.empty else None,
                        'ids': ','.join(map(str, gg['id'].tolist())),
                        'error': str(err),
                    }
                    try:
                        write_failure_record(out_base, failure_row)
                    except Exception:
                        pass
                    for rid in gg['id'].tolist():
                        update_status(str(Path(out_base) / 'manifests' / f"manifest_{config.split}.csv"), int(rid), 'FAILED', error=str(err))

    return results
