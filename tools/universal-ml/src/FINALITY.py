import os
from pathlib import Path

def dump_files(source_dir, extension, output_file, recursive=True):
    """
    Reads all files with specific extension in source_dir and appends them to output_file.
    """
    print(f"Scanning {source_dir} for {extension} files (Recursive={recursive})...")
    
    paths = []
    if recursive:
        for root, dirs, files in os.walk(source_dir):
            # Safety check to avoid venv if it somehow got nested (unlikely in src but good practice)
            if ".venv" in root: continue
            
            for file in files:
                if file.endswith(extension):
                    paths.append(Path(root) / file)
    else:
        # Non-recursive (flat)
        source_path = Path(source_dir)
        if source_path.exists():
            for file in source_path.iterdir():
                if file.is_file() and file.name.endswith(extension):
                    paths.append(file)

    # Sort for deterministic output
    paths.sort()
    
    print(f"Found {len(paths)} files. Writing to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as outfile:
        for path in paths:
            try:
                content = path.read_text(encoding='utf-8')
                
                # Header
                outfile.write("="*80 + "\n")
                outfile.write(f"FILE: {path.name}\n")
                outfile.write(f"PATH: {path}\n")
                outfile.write("="*80 + "\n\n")
                
                # Content
                outfile.write(content)
                outfile.write("\n\n")
            except Exception as e:
                print(f"Error reading {path}: {e}")
                outfile.write(f"ERROR READING FILE: {path}\n\n")

    print(f"Done. Saved to {output_file}\n")

def main():
    # Assume script is in tools/universal-ml/src/FINALITY.py
    current_file = Path(__file__).resolve()
    src_dir = current_file.parent
    project_root = src_dir.parent # tools/universal-ml
    config_dir = project_root / "config"
    
    output_code = project_root / "ALL_CODE_DUMP.txt"
    output_config = project_root / "ALL_CONFIGS_DUMP.txt"
    
    # 1. Dump Code (.py) recursively from src/
    dump_files(src_dir, ".py", output_code, recursive=True)
    
    # 2. Dump Configs (.yaml) flat from config/
    dump_files(config_dir, ".yaml", output_config, recursive=False)

if __name__ == "__main__":
    main()
