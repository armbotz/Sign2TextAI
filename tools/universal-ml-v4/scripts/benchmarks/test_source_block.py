import os
import sys
import time
import torch
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))

from src.data.blocks.sources import SyntheticGenerativeSourceBlock

def profile_block():
    config = {
        "pack_path": "G:/PythonProjects/_for_classes/Sign2TextAI/tools/synthetic_data_generator/chat_gpt_stuff/generator_pack_final.json",
        "index_path": "G:/PythonProjects/_for_classes/Sign2TextAI/tools/synthetic_data_generator/index_cache.json",
        "arrow_path": "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow/asl_citizen_train.arrow",
        "samples_per_epoch": 100000,
        "base_seed": 42,
        "phase": "phase_a",
        "template_quota": 5000,
        "semantic_quota": 2000,
        "clip_quota": 100
    }
    
    print("Initializing Source Block...")
    t0 = time.time()
    block = SyntheticGenerativeSourceBlock(config)
    print(f"Init took {time.time()-t0:.2f}s")
    
    print("\nStarting get_lengths (startup phase)...")
    t1 = time.time()
    lengths = block.lengths # Triggers get_lengths
    print(f"get_lengths (1000 recipes) took {time.time()-t1:.2f}s ({ (time.time()-t1)/1000:.4f}s per recipe)")
    
    print("\nStarting process (training phase - SIMULATING DATALOADER)...")
    count = 0
    t2 = time.time()
    # Profile first 100 samples simulating Dataset.__getitem__ behavior
    for i in range(100):
        sample = list(block.process([i]))[0]
        count += 1
        if (i+1) % 20 == 0:
            avg = (time.time()-t2) / (i+1)
            print(f"Sample {i+1}/100: Avg {avg:.4f}s per sample")
            
    total = time.time()-t2
    print(f"\nFinal throughput (Dataloader SIM): {100/total:.2f} samples/sec")
    print(f"Estimated 10,000 samples time: {total/100 * 10000 / 60:.2f} minutes")

if __name__ == "__main__":
    profile_block()
