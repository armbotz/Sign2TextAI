import pandas as pd
from pathlib import Path

def check_id_format():
    # Path to TSV
    path = Path("../../data/How2Sign/train_raw_videos/how2sign_realigned_train.csv")
    
    print(f"Loading {path}...")
    df = pd.read_csv(path, sep='\t')
    
    # Search for the ID the user mentioned or similar
    # Fragment: dANj
    target = "dANj"
    
    # Check in VIDEO_NAME or VIDEO_ID
    matches = df[df['VIDEO_NAME'].str.contains(target, na=False) | df['VIDEO_ID'].str.contains(target, na=False)]
    
    print(f"Found {len(matches)} matches for '{target}'.")
    
    if len(matches) > 0:
        row = matches.iloc[0]
        v_name = row['VIDEO_NAME']
        v_id = row['VIDEO_ID']
        
        print(f"Raw VIDEO_NAME in DataFrame: '{v_name}'")
        print(f"Raw VIDEO_ID in DataFrame:   '{v_id}'")
        
        # Check if file exists on disk
        # Config says: raw_keypoints_dir: "{data_root}/keypoints2/{split}_video_keypoints"
        # path is ../../data/...
        # so raw_dir is ../../data/keypoints2/train_video_keypoints
        raw_dir = Path("../../data/keypoints2/train_video_keypoints")
        pq_path = raw_dir / f"{v_name}.parquet"
        
        print(f"Checking for parquet file: {pq_path}")
        if pq_path.exists():
            print("File EXISTS.")
        else:
            print("File NOT FOUND.")
            
    else:
        print("No matches found. Maybe try a wider search?")

if __name__ == "__main__":
    check_id_format()
