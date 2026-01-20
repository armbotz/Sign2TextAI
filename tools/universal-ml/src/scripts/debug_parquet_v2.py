import pandas as pd
import glob
import re
import math

files = glob.glob("data/processed_data_clustered_tokens/train_data_*.parquet")
f = files[0]
print(f"Reading {f}")
df = pd.read_parquet(f, columns=['length', 'n_tokens', 'sentence'])

total = len(df)
dropped_outlier = 0
dropped_empty = 0
dropped_other = 0

print(f"Total Rows: {total}")

for i, row in df.iterrows():
    T = row['n_tokens'] # Assuming we fixed the T variable to be n_tokens
    sentence = str(row['sentence']).lower()
    english_text = re.sub(r"[^\w\s.']", '', sentence)
    english_words = len(english_text.split())
    
    if english_words == 0:
        dropped_empty += 1
        continue
        
    # Logic from asl.py
    fps = 24.0 # MATCHING MANIFEST
    avg_frames_per_word = 3.91 * (fps / 10.0)
    expected_frames = english_words * avg_frames_per_word
    upper_limit = expected_frames * 3.0
    lower_limit = expected_frames * 0.33
    
    # Buffer
    upper_limit = max(upper_limit, 50 * (fps / 10.0))
    # lower_limit = min(lower_limit, T - 1) if T > (10 * (fps / 10.0)) else 0
    # Strict copy of asl.py line 284:
    # lower_limit = min(lower_limit, T - 1) if T > (10 * (fps / 10.0)) else 0 
    # WAIT! The code in asl.py uses 'T' in the calculation of lower_limit.
    ll_buffer = min(lower_limit, T - 1) if T > 10 else 0
    
    limit_lower = ll_buffer # Actually just use the logic from the code
    
    # Re-simulating exactly
    # lower_limit starts as 0.33 * expected
    # line 284: lower_limit = min(lower_limit, T - 1) if T > (10 * (fps / 10.0)) else 0
    final_lower = min(lower_limit, T - 1) if T > 10 else 0
    
    if T > upper_limit:
        dropped_outlier += 1
        # print(f"High Drop: T={T}, Words={english_words}, Exp={expected_frames:.1f}, Limit={upper_limit:.1f}")
    elif T < final_lower:
        dropped_outlier += 1
        print(f"Low Drop: T={T}, Words={english_words}, Exp={expected_frames:.1f}, Limit={final_lower:.1f}")
    
print(f"Dropped Empty: {dropped_empty}")
print(f"Dropped Outlier: {dropped_outlier} ({dropped_outlier/total*100:.1f}%)")
