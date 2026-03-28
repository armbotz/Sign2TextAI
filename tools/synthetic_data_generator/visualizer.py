import argparse
import pyarrow.ipc as ipc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os

def render_keypoints(frames, output_path, title=""):
    """
    Renders a (T, V, C) keypoint sequence into an MP4 video.
    Assumes C >= 2 (x, y) and V=86.
    """
    T, V, C = frames.shape
    
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # We invert Y so the person is upright (images typically have Y down)
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=10, wrap=True)
    
    scatter = ax.scatter([], [], s=10, c='blue')
    
    def init():
        scatter.set_offsets(np.zeros((0, 2)))
        return scatter,
        
    def update(frame_idx):
        # Extract x and y
        pts = frames[frame_idx, :, :2]
        # Ignore zeros (padding/missing)
        valid = (pts[:, 0] > 0) | (pts[:, 1] > 0)
        scatter.set_offsets(pts[valid])
        return scatter,
        
    ani = animation.FuncAnimation(fig, update, frames=T, init_func=init, blit=True, interval=1000/30) # 30fps
    ani.save(output_path, writer='ffmpeg', fps=30)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Render synthetic sequence frames to MP4 for manual seam validation.")
    parser.add_argument("--arrow-path", required=True)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    table = ipc.open_file(args.arrow_path).read_all()
    
    for i in range(min(args.num_samples, table.num_rows)):
        sliced = table.slice(i, 1)
        
        kp_raw = sliced.column("keypoints")[0].as_py()
        if isinstance(kp_raw, bytes):
            kp_raw = np.frombuffer(kp_raw, dtype=np.float32)
            
        shape = sliced.column("shape")[0].as_py()
        kp = np.array(kp_raw, dtype=np.float32).reshape(shape)
        
        sentence = sliced.column("sentence")[0].as_py()
        english = sliced.column("text")[0].as_py()
        
        out_file = os.path.join(args.output_dir, f"sample_{i}.mp4")
        print(f"Rendering {out_file} ({shape[0]} frames)")
        print(f"  Gloss: {sentence}")
        print(f"  English: {english}")
        
        render_keypoints(kp, out_file, title=f"Gloss: {sentence}\nEn: {english}")

if __name__ == "__main__":
    main()
