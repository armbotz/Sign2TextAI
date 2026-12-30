# --- STEP 1: MOUNT GOOGLE DRIVE ---
from google.colab import drive
drive.mount('/content/drive')

# --- STEP 2: SET YOUR PATH ---
# IMPORTANT: Change 'YOUR_FOLDER_NAME' to the name of your folder on Drive
drive_path = '/content/drive/My Drive/YOUR_FOLDER_NAME' 

# --- STEP 3: THE CONVERSION SCRIPT ---
import os
import subprocess
from pathlib import Path

def convert_and_rename(root_dir):
    root_path = Path(root_dir).resolve()
    if not root_path.exists():
        print(f"Error: Path {root_path} does not exist. Check your folder name.")
        return

    print(f"Starting conversion in: {root_path}")
    exts = ('.mov', '.MOV')
    
    for dirpath, dirnames, filenames in os.walk(root_path):
        current_dir = Path(dirpath)
        parent_name = current_dir.name
        if dirpath == str(root_path): continue

        for filename in filenames:
            if filename.endswith(exts):
                src_file = current_dir / filename
                stem = src_file.stem
                
                # Naming convention: PARENT_CHILD.mp4
                new_filename = f"{parent_name}_{stem}.mp4"
                dst_file = current_dir / new_filename
                
                if dst_file.exists():
                    print(f"Already exists, skipping: {dst_file.name}")
                    continue
                
                print(f"Converting: {src_file.name} -> {new_filename}")
                cmd = ['ffmpeg', '-i', str(src_file), '-vcodec', 'libx264', '-acodec', 'aac', '-crf', '23', '-y', str(dst_file)]
                
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    print(f"Successfully created: {new_filename}")
                except Exception as e:
                    print(f"Failed to convert {src_file.name}: {e}")

# --- STEP 4: RUN IT ---
convert_and_rename(drive_path)
