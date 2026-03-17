import argparse
import json
from pathlib import Path

from asl_inference import ASLInferenceService


def main():
    parser = argparse.ArgumentParser(description="Quick ASL inference smoke test")
    parser.add_argument(
        "--image",
        type=str,
        default="",
        help="Path to an image or video file (e.g. .jpg, .png, .mp4)",
    )
    parser.add_argument(
        "--video",
        action="store_true",
        help="Treat the input as a video file and send it as video/mp4",
    )
    args = parser.parse_args()

    svc = ASLInferenceService()
    health = svc.health()
    print("ASL health:")
    print(json.dumps(health, indent=2))

    if args.image:
        p = Path(args.image)
        if not p.exists():
            raise SystemExit(f"File not found: {p}")

        # Choose content type:
        # - explicit --video flag → video/mp4
        # - otherwise, guess from extension and fall back to image/jpeg
        content_type = "image/jpeg"
        suffix = p.suffix.lower()
        if args.video or suffix in {".mp4", ".mov", ".webm", ".mkv"}:
            content_type = "video/mp4"

        result = svc.predict_media_bytes(p.read_bytes(), content_type=content_type, top_k=3)
        print("\nPrediction:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
