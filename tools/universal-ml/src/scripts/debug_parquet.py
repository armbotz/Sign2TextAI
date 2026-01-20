import pandas as pd
import glob

files = glob.glob("data/processed_data_clustered_tokens/train_data_*.parquet")
if not files:
    print("No files found!")
    exit()


print(f"Scanning {len(files)} files...")
all_n = []
for f in files:
    try:
        df = pd.read_parquet(f, columns=['n_tokens'])
        all_n.extend(df['n_tokens'].tolist())
    except Exception as e:
        print(f"Error {f}: {e}")

s = pd.Series(all_n)
print("\nGlobal Stats for n_tokens:")
print(s.describe())
print(f"Greater than 200: {(s > 200).sum()} / {len(s)} ({(s > 200).mean()*100:.1f}%)")

