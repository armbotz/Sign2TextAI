import json
from pathlib import Path
import sys

def main():
    # Specifically for the V12 28-channel ASL Citizen dataset caching built earlier
    output_dir = Path("G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow")
    
    if not output_dir.exists():
        print(f"Error: {output_dir} does not exist.")
        sys.exit(1)
        
    metadata_path = output_dir / "features_metadata.json"
    
    # We hand-code the size mapping of each active feature in V12 28-channels
    # Since V12 built this specific arrow cache:
    # 0:3 = x,y,z
    # 3:7 = p_score, vx,vy,vz (if v added before KinematicsBlock, but KinematicsBlock actually computes v on the fly if not present)
    # Wait, looking at processing.py in V12, the base extracted features are: x,y,z (3 channels) + maybe p_score? But usually x,y,z,p_score = 4 channels. But let's check processing.
    # Actually, from the config: 
    # original input channels = 7 (x,y,z,p_score + something?) Let's define the ranges mathematically.
    # The config says "7 raw". which means x, y, z, p. The remaining 3 might be bone/velocities? Wait, Base is 7 channels exactly per `asl_signnet_v12.yaml` comment: `28 channels (7 raw + 21 feature engineered)`.
    # Let's map exactly as requested.
    
    metadata = {
        "channel_layout": {
            "base": [0, 7],
            "KinematicsBlock": [7, 13],               # +6
            "RelativeCoordinatesBlock": [13, 16],     # +3
            "InteractionFeatureBlock": [16, 25],      # +9
            "BoneFeatureBlock": [25, 28]              # +3
        },
        "total_channels": 28
    }
    
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"Successfully generated offline feature metadata at {metadata_path}")
    print(json.dumps(metadata, indent=4))

if __name__ == "__main__":
    main()
