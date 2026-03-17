import argparse
import json
from pathlib import Path

from asl_inference import ASLInferenceService


def main():
    parser = argparse.ArgumentParser(description="Quick ASL inference smoke test")
    parser.add_argument("--image", type=str, default="", help="Optional image path to run one prediction")
    args = parser.parse_args()

    svc = ASLInferenceService()
    health = svc.health()
    print("ASL health:")
    print(json.dumps(health, indent=2))

    if args.image:
        p = Path(args.image)
        if not p.exists():
            raise SystemExit(f"Image not found: {p}")
        result = svc.predict_media_bytes(p.read_bytes(), content_type="image/jpeg", top_k=3)
        print("\nPrediction:")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
