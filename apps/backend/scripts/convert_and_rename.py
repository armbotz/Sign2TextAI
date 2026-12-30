import os
import subprocess
import argparse
from pathlib import Path

def convert_videos(root_dir):
    root_path = Path(root_dir).resolve()
    if not root_path.exists():
        print(f"Error: Path {root_path} does not exist.")
        return

    print(f"Scanning: {root_path}")
    
    # Supported extensions
    exts = ('.mov', '.MOV')
    
    for dirpath, dirnames, filenames in os.walk(root_path):
        current_dir = Path(dirpath)
        parent_name = current_dir.name
        
        # Skip root directory if it has no parent in the scan
        if dirpath == str(root_path):
            continue

        for filename in filenames:
            if filename.endswith(exts):
                src_file = current_dir / filename
                stem = src_file.stem
                
                # Naming convention: parentFolderName_childName.mp4
                new_filename = f"{parent_name}_{stem}.mp4"
                dst_file = current_dir / new_filename
                
                if dst_file.exists():
                    print(f"Skipping (already exists): {dst_file.name}")
                    continue
                
                print(f"Converting: {src_file.name} -> {new_filename}")
                
                # ffmpeg command
                # -i: input
                # -vcodec libx264: reliable h264 encoding
                # -acodec aac: reliable audio
                # -crf 23: standard quality
                cmd = [
                    'ffmpeg',
                    '-i', str(src_file),
                    '-vcodec', 'libx264',
                    '-acodec', 'aac',
                    '-crf', '23',
                    '-y', # overwrite if exists
                    str(dst_file)
                ]
                
                try:
                    subprocess.run(cmd, check=True, capture_output=True)
                    print(f"Successfully converted: {new_filename}")
                except subprocess.CalledProcessError as e:
                    print(f"Error converting {src_file.name}:")
                    print(e.stderr.decode())
                except FileNotFoundError:
                    print("Error: 'ffmpeg' not found in your system PATH. Please install it first.")
                    return

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert .MOV to .MP4 and rename based on parent folder.")
    parser.get_default('root')
    parser.add_argument("root", help="The root directory of your Google Drive folders.")
    
    args = parser.parse_args()
    convert_videos(args.root)
