r"""
CPU Throughput Benchmark - measures data loading speed with and without augmentations.

Usage:
    $env:PYTHONPATH="."; .venv\Scripts\python scripts/benchmarks/cpu_throughput.py --config config/asl_signnet_v3.yaml
    $env:PYTHONPATH="."; .venv\Scripts\python scripts/benchmarks/cpu_throughput.py --config config/asl_signnet_v3.yaml --no-aug
"""
import time
import torch
import logging
import argparse
from src.core.config import load_config
from src.core.registry import auto_discover, get as get_from_registry
from src.data.adapters.runtime import RuntimeDataAdapter
from src.data.normalizer import PoseNormalizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("CPUThroughput")


def build_loader(config, use_augmentations: bool):
    """Build a train DataLoader from config, optionally without augmentations."""
    train_source = get_from_registry("blocks", "ArrowSourceBlock")({
        "arrow_path": config.data.train_path,
        "split": "train"
    })

    # Normalizer
    normalize_mode = getattr(config.data, "normalize", False)
    normalizer = PoseNormalizer(mode=normalize_mode) if normalize_mode else None

    # Augmentations
    augmentations = None
    if use_augmentations:
        aug_configs = getattr(config.data, "augmentations", None)
        if aug_configs:
            augmentations = []
            for aug_conf in aug_configs:
                aug_type = aug_conf.get("type") if isinstance(aug_conf, dict) else getattr(aug_conf, "type", None)
                if aug_type:
                    aug_cls = get_from_registry("augmentation", aug_type)
                    aug_params = dict(aug_conf) if isinstance(aug_conf, dict) else {k: getattr(aug_conf, k) for k in dir(aug_conf) if not k.startswith('_')}
                    augmentations.append(aug_cls(aug_params))

    task_mode = getattr(config.data, "task_mode", "classification")
    adapter = RuntimeDataAdapter(
        tokenizer=None,
        normalizer=normalizer,
        task_mode=task_mode,
        augmentations=augmentations
    )

    train_conf = getattr(config, "training", None)
    loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
    sampler_type = getattr(train_conf, "sampler", "bucket") if train_conf else "bucket"
    max_vram_tokens = getattr(train_conf, "max_vram_tokens", None) if train_conf else None

    loader_config = {
        "batch_size": config.training.batch_size,
        "num_workers": config.system.num_workers,
        "persistent_workers": getattr(train_conf, "persistent_workers", True),
        "pin_memory": getattr(train_conf, "pin_memory", True),
        "prefetch_factor": getattr(train_conf, "prefetch_factor", 2),
        "sampler": sampler_type,
        "max_vram_tokens": max_vram_tokens,
        "drop_last": getattr(train_conf, "drop_last", False),
        "shuffle": True,
    }

    return loader_block_cls(train_source, adapter, loader_config)


def measure_throughput(loader, num_batches: int = 200, warmup: int = 10):
    """Measure batches/sec and samples/sec."""
    logger.info(f"Warming up ({warmup} batches)...")
    it = iter(loader.loader)
    for i in range(warmup):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader.loader)
            batch = next(it)

    logger.info(f"Measuring ({num_batches} batches)...")
    total_samples = 0
    start = time.perf_counter()

    for i in range(num_batches):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader.loader)
            batch = next(it)
        total_samples += batch["keypoints"].shape[0]

    elapsed = time.perf_counter() - start
    batches_per_sec = num_batches / elapsed
    samples_per_sec = total_samples / elapsed

    return {
        "batches": num_batches,
        "samples": total_samples,
        "elapsed_s": elapsed,
        "batches_per_sec": batches_per_sec,
        "samples_per_sec": samples_per_sec,
    }


def main():
    parser = argparse.ArgumentParser(description="CPU Throughput Benchmark")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--num-batches", type=int, default=200, help="Batches to measure")
    parser.add_argument("--no-aug", action="store_true", help="Disable augmentations for comparison")
    args, overrides = parser.parse_known_args()

    auto_discover("src")
    config = load_config(args.config, overrides)

    use_aug = not args.no_aug
    aug_label = "WITH augmentations" if use_aug else "WITHOUT augmentations"
    logger.info(f"Building loader {aug_label}...")

    loader = build_loader(config, use_augmentations=use_aug)

    results = measure_throughput(loader, num_batches=args.num_batches)

    print(f"\n{'='*60}")
    print(f"  CPU THROUGHPUT BENCHMARK ({aug_label})")
    print(f"{'='*60}")
    print(f"  Workers:         {config.system.num_workers}")
    print(f"  Batch size:      {config.training.batch_size}")
    print(f"  Batches:         {results['batches']}")
    print(f"  Samples:         {results['samples']:,}")
    print(f"  Elapsed:         {results['elapsed_s']:.2f}s")
    print(f"  Batches/sec:     {results['batches_per_sec']:.1f}")
    print(f"  Samples/sec:     {results['samples_per_sec']:.0f}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
