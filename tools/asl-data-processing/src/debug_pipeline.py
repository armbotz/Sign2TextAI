import argparse
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from preprocess import process_sentence
from normalization import RotationNormalizer
from feature_selection import FeatureSelector
import sys

# Add src to path if needed
sys.path.append(str(Path(__file__).parent))

def draw_landmarks(frame, landmarks, confidence, width, height, scale, offset_x, offset_y):
    """
    Draws landmarks on a black frame.
    landmarks: (N, 2) normalized coordinates.
    confidence: (N,) confidence scores.
    """
    # Scale normalized coords back to image size
    # Normalized coords are roughly centered at 0,0 and scaled by shoulder width.
    # We need to map them to screen space.
    
    center_x = width // 2
    center_y = height // 2 # Center of screen
    
    for i, (x, y) in enumerate(landmarks):
        conf = confidence[i]
        if conf < 0.5: # Increased threshold to hide interpolation artifacts
            continue
            
        # Map to screen
        # Y-Axis: Reverted to standard (y * scale) because rotation fix (L-R)
        # should handle the orientation correctly.
        px = int((x - offset_x) * scale + center_x)
        py = int((y - offset_y) * scale + center_y)
        
        # Color based on index (Pose vs Face vs Hands)
        # Pose: 8
        # Face: 36
        # LH: 21
        # RH: 21
        if i < 8:
            color = (0, 255, 0) # Green (Pose)
        elif i < 44:
            color = (0, 0, 255) # Red (Face)
        else:
            color = (255, 0, 0) # Blue (Hands)
            
        # Opacity? OpenCV doesn't support alpha blending easily on circles without overlay.
        # We'll just modulate radius or color intensity.
        intensity = int(255 * conf)
        # color = (color[0], color[1], intensity) # This might look weird if BGR
        
        cv2.circle(frame, (px, py), 2, color, -1)

    # Draw Derived Visualization (Neck, Mid-Hip, Lines)
    # Indices: 0=LS, 1=RS, 6=LH, 7=RH
    if confidence[0] > 0.1 and confidence[1] > 0.1 and confidence[6] > 0.1 and confidence[7] > 0.1:
        l_shoulder = landmarks[0]
        r_shoulder = landmarks[1]
        l_hip = landmarks[6]
        r_hip = landmarks[7]
        
        neck = (l_shoulder + r_shoulder) / 2.0
        mid_hip = (l_hip + r_hip) / 2.0
        
        # Helper for screen mapping
        def to_screen(pt):
            return (int((pt[0] - offset_x) * scale + center_x), int((pt[1] - offset_y) * scale + center_y))
            
        # Draw Lines
        cv2.line(frame, to_screen(l_hip), to_screen(r_hip), (255, 0, 255), 2) # Magenta Hip Line
        cv2.line(frame, to_screen(neck), to_screen(mid_hip), (255, 255, 0), 2) # Cyan Torso Line
        
        # Draw Points
        cv2.circle(frame, to_screen(neck), 6, (0, 255, 255), -1) # Yellow Neck
        cv2.circle(frame, to_screen(mid_hip), 6, (255, 0, 255), -1) # Magenta Mid-Hip

def draw_landmarks_raw(frame, row, width, height):
    """Draws raw MediaPipe landmarks on the frame."""
    # Helper to draw list of landmarks
    def draw_list(lms, color):
        if len(lms) > 0:
            for lm in lms:
                x = int(lm.get('x', 0) * width)
                y = int(lm.get('y', 0) * height)
                cv2.circle(frame, (x, y), 2, color, -1)

    draw_list(row['pose'], (0, 255, 0))
    draw_list(row['face'], (0, 0, 255))
    draw_list(row['left_hand'], (255, 0, 0))
    draw_list(row['right_hand'], (255, 0, 0))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True, help="Path to raw parquet file")
    parser.add_argument("--raw_video", help="Path to original MP4 video")
    parser.add_argument("--fps", type=float, default=10.0, help="Target FPS (default: 10.0)")
    parser.add_argument("--out", default="debug_output.mp4", help="Output video path")
    args = parser.parse_args()
    
    pq_path = Path(args.video)
    if not pq_path.exists():
        print(f"File not found: {pq_path}")
        return
        
    # Try to find raw video if not provided
    raw_video_path = args.raw_video
    if not raw_video_path:
        # Infer from filename: _ID.parquet -> _ID.mp4
        # Assumes standard directory structure
        vid_id = pq_path.stem.replace('.parquet', '')
        # Search in likely locations
        # If running from root, data is in ./data
        # If running from src, data is in ../../data
        search_roots = ["data", "../../data", "../data"]
        candidates = []
        for root in search_roots:
            candidates.extend(list(Path(root).rglob(f"{vid_id}.mp4")))
            
        if candidates:
            raw_video_path = str(candidates[0])
            print(f"Found raw video: {raw_video_path}")
        else:
            print("Warning: Could not find raw video. Top-Left panel will be black.")
            
    print(f"Loading {pq_path}...")
    df = pd.read_parquet(pq_path)
    df = df.sort_values('timestamp')
    
    # Process the whole video as one sentence
    start_s = df['timestamp'].min()
    end_s = df['timestamp'].max() + 0.1
    
    print(f"Running pipeline at {args.fps} FPS...")
        
    result = process_sentence(df, start_s, end_s, target_fps=args.fps)
    
    if not result:
        print("Pipeline returned no data!")
        return
        
    # Result is flat list. Reshape.
    flat_data = result['keypoints']
    T = result['length']
    
    # Infer N
    N = len(flat_data) // (T * 7)
    print(f"DEBUG: Inferred N={N}")
    
    data = np.array(flat_data).reshape(T, N, 7)
    
    # Print Stats
    print(f"--- Metrics ---")
    print(f"Samples: {T}")
    print(f"X range: {data[:,:,0].min():.4f} to {data[:,:,0].max():.4f}")
    print(f"Y range: {data[:,:,1].min():.4f} to {data[:,:,1].max():.4f}")
    vel = data[:,:,2:4]
    acc = data[:,:,4:6]
    print(f"Vel range: {vel.min():.4f} to {vel.max():.4f}")
    print(f"Acc range: {acc.min():.4f} to {acc.max():.4f}")
    
    # --- Validation: Torso Height Check ---
    print("\n--- Validation ---")
    
    # 1. Get Resampled Un-normalized Data (coords_3d)
    if 'coords_3d' in result:
        coords_3d = np.array(result['coords_3d']) # (T, 92, 3)
        
        # Indices in Reduced Set (92):
        # 0: LS, 1: RS, 6: LH, 7: RH
        raw_ls = coords_3d[:, 0, :]
        raw_rs = coords_3d[:, 1, :]
        raw_lh = coords_3d[:, 6, :]
        raw_rh = coords_3d[:, 7, :]
        
        raw_neck = (raw_ls + raw_rs) / 2.0
        raw_mid_hip = (raw_lh + raw_rh) / 2.0
        raw_vec = raw_neck - raw_mid_hip
        # Use 2D Norm to match normalization.py
        raw_torso_heights = np.linalg.norm(raw_vec[:, :2], axis=1)
        
        # 2. Processed Torso Heights
        proc_ls = data[:, 0, :2]
        proc_rs = data[:, 1, :2]
        proc_lh = data[:, 6, :2]
        proc_rh = data[:, 7, :2]
        
        proc_neck = (proc_ls + proc_rs) / 2.0
        proc_mid_hip = (proc_lh + proc_rh) / 2.0
        proc_vec = proc_neck - proc_mid_hip
        proc_torso_heights = np.linalg.norm(proc_vec, axis=1)
        
        # 3. Compare
        if len(raw_torso_heights) > 0:
            median_raw = np.median(raw_torso_heights)
            scale_ref = np.percentile(raw_torso_heights, 90) # The scaling factor used
            
            median_proc = np.median(proc_torso_heights)
            
            reconstructed_median = median_proc * scale_ref
            
            diff = abs(median_raw - reconstructed_median)
            error_pct = (diff / median_raw) * 100
            
            print(f"Median Raw (Resampled) Height: {median_raw:.6f}")
            print(f"Scaling Factor (90th%):        {scale_ref:.6f}")
            print(f"Median Processed Height:       {median_proc:.6f}")
            print(f"Reconstructed Median:          {reconstructed_median:.6f}")
            print(f"Difference:                    {diff:.6f}")
            print(f"Error:                         {error_pct:.6f}%")
            
            if error_pct > 0.001: # Strict check
                print("WARNING: Discrepancy > 0.001%! Check normalization logic.")
            else:
                print("SUCCESS: Processed data matches Original proportions exactly.")
    else:
        print("WARNING: 'coords_3d' not found in result. Skipping validation.")
            
    # Visualization Setup
    width, height = 640, 480
    fps = args.fps

    # Calculate centering offsets and scale
    min_x = data[:,:,0].min()
    max_x = data[:,:,0].max()
    min_y = data[:,:,1].min()
    max_y = data[:,:,1].max()
    
    range_x = max_x - min_x
    range_y = max_y - min_y
    
    # Fit to screen with padding
    padding = 0.1
    scale_x = (width * (1 - 2*padding)) / range_x
    scale_y = (height * (1 - 2*padding)) / range_y
    scale = min(scale_x, scale_y)
    
    print(f"Auto-Scaling: Range X={range_x:.2f}, Range Y={range_y:.2f} -> Scale={scale:.2f}")
    
    offset_x = (min_x + max_x) / 2.0
    offset_y = (min_y + max_y) / 2.0
    
    # Visualization Setup
    # ... (width/height defined above)
    
    # Canvas: 2x2 Grid -> (Height*2, Width*2)
    canvas_w = width * 2
    canvas_h = height * 2
    
    out = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (canvas_w, canvas_h))
    
    # Open Raw Video
    cap = None
    if raw_video_path:
        cap = cv2.VideoCapture(raw_video_path)
    
    # Time mapping
    
    for t in range(T):
        # 1. Top-Left: Original Video
        frame_tl = np.zeros((height, width, 3), dtype=np.uint8)
        current_time = start_s + t * (1.0 / fps)
        
        if cap:
            cap.set(cv2.CAP_PROP_POS_MSEC, current_time * 1000)
            ret, raw_frame = cap.read()
            if ret:
                frame_tl = cv2.resize(raw_frame, (width, height))
            else:
                cv2.putText(frame_tl, "End of Video", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.putText(frame_tl, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 2. Bottom-Left: Raw Landmarks (MediaPipe)
        frame_bl = np.zeros((height, width, 3), dtype=np.uint8)
        # Find closest row in DF
        idx = (np.abs(df['timestamp'] - current_time)).argmin()
        row = df.iloc[idx]
        draw_landmarks_raw(frame_bl, row, width, height)
        cv2.putText(frame_bl, "Raw Landmarks", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 3. Top-Right: Processed Output
        frame_tr = np.zeros((height, width, 3), dtype=np.uint8)
        landmarks = data[t, :, :2]
        confidence = data[t, :, 6]
        draw_landmarks(frame_tr, landmarks, confidence, width, height, scale, offset_x, offset_y)
        cv2.putText(frame_tr, "Processed (Rotated)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # 4. Bottom-Right: Metrics
        frame_br = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Calculate stats
        vel_t = data[t, :, 2:4] # (N, 2)
        acc_t = data[t, :, 4:6] # (N, 2)
        
        avg_vel = np.mean(np.linalg.norm(vel_t, axis=1))
        max_vel = np.max(np.linalg.norm(vel_t, axis=1))
        avg_acc = np.mean(np.linalg.norm(acc_t, axis=1))
        
        y_pos = 50
        cv2.putText(frame_br, "Metrics", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame_br, f"Time: {current_time:.2f}s", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); y_pos += 40
        cv2.putText(frame_br, f"Avg Vel: {avg_vel:.4f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); y_pos += 40
        cv2.putText(frame_br, f"Max Vel: {max_vel:.4f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); y_pos += 40
        cv2.putText(frame_br, f"Avg Acc: {avg_acc:.4f}", (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); y_pos += 40
        
        # Assemble Grid
        top = np.hstack((frame_tl, frame_tr))
        bottom = np.hstack((frame_bl, frame_br))
        grid = np.vstack((top, bottom))
        
        out.write(grid)
        
    out.release()
    if cap:
        cap.release()
    print(f"Saved visualization to {args.out}")

if __name__ == "__main__":
    main()
