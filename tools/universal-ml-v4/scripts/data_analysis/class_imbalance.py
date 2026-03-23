"""
Class Imbalance Analysis — Compare train vs val Arrow files.

Reports:
  - Total samples per split
  - Class distribution statistics (min/max/median/std)
  - Top 20 most common and 20 rarest classes  
  - Overlap analysis (classes in val but rare/absent in train)
  - Imbalance ratio and Gini coefficient

Usage:
    python scripts/data_analysis/class_imbalance.py
"""
import os
import sys
import json
import numpy as np
import pyarrow as pa
from collections import Counter

# Paths
ARROW_DIR = "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow"
TRAIN_PATH = os.path.join(ARROW_DIR, "asl_citizen_train.arrow")
VAL_PATH = os.path.join(ARROW_DIR, "asl_citizen_val.arrow")
VOCAB_PATH = os.path.join(ARROW_DIR, "gloss_vocab.json")


def load_class_ids(arrow_path: str) -> np.ndarray:
    """Load class_id column from Arrow file."""
    source = pa.memory_map(arrow_path)
    reader = pa.ipc.open_file(source)
    table = reader.read_all()
    class_ids = table.column("class_id").to_pylist()
    source.close()
    return np.array(class_ids, dtype=np.int32)


def gini_coefficient(counts: np.ndarray) -> float:
    """Compute Gini coefficient of class distribution. 0 = perfectly balanced, 1 = maximally imbalanced."""
    sorted_counts = np.sort(counts)
    n = len(sorted_counts)
    cumulative = np.cumsum(sorted_counts)
    return (2.0 * np.sum((np.arange(1, n + 1) * sorted_counts)) / (n * np.sum(sorted_counts))) - (n + 1) / n


def analyze_split(class_ids: np.ndarray, name: str, id_to_gloss: dict) -> Counter:
    """Analyze and print class distribution for one split."""
    counter = Counter(class_ids.tolist())
    counts = np.array(list(counter.values()))
    n_classes = len(counter)

    print(f"\n{'='*60}")
    print(f"  {name.upper()} SPLIT")
    print(f"{'='*60}")
    print(f"  Total samples:    {len(class_ids):,}")
    print(f"  Unique classes:   {n_classes:,}")
    print(f"  Samples/class:")
    print(f"    Min:    {counts.min()}")
    print(f"    Max:    {counts.max()}")
    print(f"    Mean:   {counts.mean():.1f}")
    print(f"    Median: {np.median(counts):.0f}")
    print(f"    Std:    {counts.std():.1f}")
    print(f"  Imbalance ratio (max/min):  {counts.max() / max(counts.min(), 1):.1f}x")
    print(f"  Gini coefficient:           {gini_coefficient(counts):.4f}")

    # Distribution buckets
    buckets = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 50), (51, 100), (101, float('inf'))]
    print(f"\n  Class count distribution:")
    for lo, hi in buckets:
        hi_str = f"{int(hi)}" if hi != float('inf') else "∞"
        n = np.sum((counts >= lo) & (counts <= hi))
        pct = 100.0 * n / n_classes
        bar = "█" * int(pct / 2)
        print(f"    [{lo:>3}-{hi_str:>4}] samples: {n:>5} classes ({pct:5.1f}%) {bar}")

    # Top 20 most common
    print(f"\n  Top 20 most common:")
    for cid, cnt in counter.most_common(20):
        gloss = id_to_gloss.get(cid, f"ID_{cid}")
        print(f"    {gloss:<30s} {cnt:>5}")

    # 20 rarest
    print(f"\n  20 rarest:")
    for cid, cnt in counter.most_common()[-20:]:
        gloss = id_to_gloss.get(cid, f"ID_{cid}")
        print(f"    {gloss:<30s} {cnt:>5}")

    return counter


def compare_splits(train_counter: Counter, val_counter: Counter, id_to_gloss: dict):
    """Compare class distributions between train and val."""
    train_classes = set(train_counter.keys())
    val_classes = set(val_counter.keys())

    only_train = train_classes - val_classes
    only_val = val_classes - train_classes
    common = train_classes & val_classes

    print(f"\n{'='*60}")
    print(f"  TRAIN vs VAL COMPARISON")
    print(f"{'='*60}")
    print(f"  Classes in both:      {len(common):,}")
    print(f"  Classes only in train: {len(only_train):,}")
    print(f"  Classes only in val:   {len(only_val):,}")

    if only_val:
        print(f"\n  ⚠️  Classes in VAL but NOT in TRAIN (model can never learn these):")
        for cid in sorted(only_val):
            gloss = id_to_gloss.get(cid, f"ID_{cid}")
            print(f"    {gloss:<30s} (val count: {val_counter[cid]})")

    # Check for severe imbalance: classes with many val samples but few train samples
    print(f"\n  Classes with worst train/val ratio (most underrepresented in train):")
    ratios = []
    for cid in common:
        train_frac = train_counter[cid] / sum(train_counter.values())
        val_frac = val_counter[cid] / sum(val_counter.values())
        if val_frac > 0:
            ratios.append((cid, train_frac / val_frac, train_counter[cid], val_counter[cid]))

    ratios.sort(key=lambda x: x[1])
    print(f"    {'Gloss':<30s} {'Ratio':>6s}  {'Train':>6s}  {'Val':>5s}")
    print(f"    {'-'*30} {'-'*6}  {'-'*6}  {'-'*5}")
    for cid, ratio, tc, vc in ratios[:20]:
        gloss = id_to_gloss.get(cid, f"ID_{cid}")
        print(f"    {gloss:<30s} {ratio:>6.2f}  {tc:>6}  {vc:>5}")

    # Overall distribution similarity
    all_classes = sorted(train_classes | val_classes)
    train_dist = np.array([train_counter.get(c, 0) for c in all_classes], dtype=np.float64)
    val_dist = np.array([val_counter.get(c, 0) for c in all_classes], dtype=np.float64)
    train_dist /= train_dist.sum()
    val_dist /= val_dist.sum()

    # Jensen-Shannon divergence
    m = 0.5 * (train_dist + val_dist)
    eps = 1e-12
    kl_tm = np.sum(train_dist * np.log((train_dist + eps) / (m + eps)))
    kl_vm = np.sum(val_dist * np.log((val_dist + eps) / (m + eps)))
    jsd = 0.5 * (kl_tm + kl_vm)
    print(f"\n  Jensen-Shannon Divergence:  {jsd:.6f}  (0 = identical, ~0.7 = very different)")
    print(f"  Correlation of class freqs: {np.corrcoef(train_dist, val_dist)[0,1]:.4f}")


def main():
    # Load vocab for gloss names
    id_to_gloss = {}
    if os.path.exists(VOCAB_PATH):
        with open(VOCAB_PATH) as f:
            gloss_to_id = json.load(f)
        id_to_gloss = {v: k for k, v in gloss_to_id.items()}
        print(f"Loaded vocab: {len(id_to_gloss)} glosses")

    print(f"\nLoading Arrow files...")
    train_ids = load_class_ids(TRAIN_PATH)
    val_ids = load_class_ids(VAL_PATH)

    train_counter = analyze_split(train_ids, "train (train+test combined)", id_to_gloss)
    val_counter = analyze_split(val_ids, "val", id_to_gloss)
    compare_splits(train_counter, val_counter, id_to_gloss)

    print(f"\n{'='*60}")
    print(f"  DONE")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
