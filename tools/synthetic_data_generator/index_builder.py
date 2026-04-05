import sys
import json
import pyarrow.ipc as ipc
from collections import defaultdict
import argparse
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Build synthetic data index maps with strict leakage protection.")
    parser.add_argument("--pack-path", required=True, help="Path to generator_pack_final.json")
    parser.add_argument("--pool-paths", nargs="+", required=True, help="Paths to Arrow files to use as isolated clip pools (e.g. train.arrow)")
    parser.add_argument("--exclude-paths", nargs="*", default=[], help="Paths to Arrow files to use as leakage blocklists (e.g. val.arrow)")
    parser.add_argument("--output", required=True, help="Path to save index_cache.json")
    
    args = parser.parse_args()
    
    print(f"Loading generator pack from {args.pack_path}")
    with open(args.pack_path, "r", encoding="utf-8") as f:
        pack = json.load(f)
        
    canonical_glosses = pack.get("canonical_entries", {})
    
    # 1. Gather all allowed surface variants
    surface_to_canonical = {}
    for canon_str, meta in canonical_glosses.items():
        if meta.get("generation_status", "") == "avoid_early":
            continue
            
        for variant in meta.get("surface_variants", []):
            surface_to_canonical[variant] = canon_str
    
    print(f"Tracking {len(surface_to_canonical)} allowed surface variants.")
    
    # 2. Build anti-leakage blocklist
    blocked_video_ids = set()
    for exp_path in args.exclude_paths:
        print(f"Scanning EXCLUDE pool: {exp_path}")
        try:
            table = ipc.open_file(exp_path).read_all()
            for vid in table.column("video_id"):
                blocked_video_ids.add(vid.as_py())
        except Exception as e:
            print(f"Warning: could not read {exp_path}: {e}")
            
    print(f"Loaded {len(blocked_video_ids)} blocked video IDs from hold-out sets.")
            
    # 3. Scan the pools
    index_cache = {
        "semantic_to_surface": {},
        "surface_to_samples": defaultdict(list)
    }
    
    # Populate the bidirectional mapping based purely on config first
    for canon_str, meta in canonical_glosses.items():
        if meta.get("generation_status", "") != "avoid_early":
            index_cache["semantic_to_surface"][canon_str] = meta.get("surface_variants", [])
    
    for pool_file in args.pool_paths:
        print(f"Scanning INCLUDE pool: {pool_file}")
        try:
            reader = ipc.open_file(pool_file)
            table = reader.read_all()
            
            texts = table.column("text").to_pylist()
            shapes = table.column("shape").to_pylist()
            video_ids = table.column("video_id").to_pylist()
            
            for i in tqdm(range(len(texts)), desc=f"Indexing {pool_file}"):
                vid = video_ids[i]
                if vid in blocked_video_ids:
                    continue  # Leakage prevented
                    
                surface_label = texts[i].strip().upper()
                
                if surface_label in surface_to_canonical:
                    # Valid synthetic generation clip!
                    clip_len = shapes[i][0]
                    # We store the physical file path and row index so the stitcher can O(1) fetch it
                    index_cache["surface_to_samples"][surface_label].append({
                        "file_path": pool_file,
                        "row_index": i,
                        "video_id": vid,
                        "length": clip_len
                    })
                    
        except Exception as e:
            print(f"Failed to scan {pool_file}: {e}")
            sys.exit(1)
            
    # Stats
    total_clips = 0
    missing_variants = []
    
    for variant in surface_to_canonical.keys():
        count = len(index_cache["surface_to_samples"].get(variant, []))
        total_clips += count
        if count == 0:
            missing_variants.append(variant)
            
    print(f"\nIndex Summary:")
    print(f"Total usable isolated clips: {total_clips}")
    print(f"Surface variants with NO clips: {len(missing_variants)} / {len(surface_to_canonical)}")
    
    if len(missing_variants) > 0:
        print(f"Example missing variants: {missing_variants[:10]}")
        
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(index_cache, f, indent=2)
        
    print(f"Index successfully saved to {args.output}")

if __name__ == "__main__":
    main()
