import argparse
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from config import get_configs
from runner import ExperimentRunner

DEFAULT_VIDEO = r"G:\PythonProjects\_for_classes\Sign2TextAI\data\How2Sign\val_raw_videos\raw_videos\_2FBDaOPYig-3-rgb_front.mp4"

def main():
    parser = argparse.ArgumentParser(description="Run MediaPipe Benchmarks")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO, help="Path to video file")
    parser.add_argument("--output", type=str, default="results", help="Output directory")
    args = parser.parse_args()

    video_path = Path(args.video)
    output_dir = Path(__file__).parent / "data" / args.output
    output_dir.mkdir(parents=True, exist_ok=True)

    configs = list(get_configs())
    results = []

    print(f"Starting Benchmark on {video_path.name}")
    print(f"Total Configurations: {len(configs)}")

    for i, cfg in enumerate(tqdm(configs, desc="Running Experiments")):
        runner = ExperimentRunner(video_path, cfg, output_dir)
        try:
            res = runner.run()
            results.append(res)
        except Exception as e:
            print(f"Failed config {cfg}: {e}")

    # Save CSV
    df = pd.DataFrame(results)
    csv_path = output_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")

    # Generate Markdown Report
    report_path = output_dir / "experiment_results.md"
    with open(report_path, "w") as f:
        f.write(f"# MediaPipe Benchmark Results\n\n")
        f.write(f"**Video**: `{video_path.name}`\n")
        f.write(f"**Total Frames**: {results[0]['total_frames'] if results else 0}\n\n")
        
        f.write("## Summary Table\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n")
        
        f.write("## Analysis\n")
        best_fps = df.loc[df['fps'].idxmax()]
        f.write(f"- **Fastest Config**: {best_fps['fps']:.2f} FPS (Complexity {best_fps['model_complexity']})\n")
        
        best_quality = df.loc[df['avg_face_landmarks'].idxmax()]
        f.write(f"- **Most Detailed**: {best_quality['avg_face_landmarks']:.1f} Face Landmarks (Refine {best_quality['refine_face_landmarks']})\n")

    print(f"Report generated at {report_path}")

if __name__ == "__main__":
    main()
