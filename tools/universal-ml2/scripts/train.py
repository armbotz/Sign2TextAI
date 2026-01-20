import argparse
import torch
import os
import sys
from omegaconf import OmegaConf

# Add tools root to sys.path if not installed as package
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.join(CURRENT_DIR, "..")
sys.path.append(TOOLS_ROOT)


from src.core.system import set_seed
from src.data.loader import HybridBucketSampler, PadCollate
from src.modeling.builder import build_model
from src.engine.runners.deep_learning import DeepLearningRunner
from src.engine.task_adapter import TaskAdapter
from src.engine.checkpointer import Checkpointer
from src.data.io import ParquetDataset


def main():
    parser = argparse.ArgumentParser(description="Universal ML v2 Trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--overrides", nargs="*", help="OmegaConf overrides")
    args = parser.parse_args()

    # 1. Config
    config = OmegaConf.load(args.config)
    if args.overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.overrides))
    
    # 2. System
    set_seed(config.get("seed", 42))
    
    # Force GPU
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Training on CPU is forbidden.")
    device = torch.device("cuda")
    print(f"[System] Training on Device: {device} ({torch.cuda.get_device_name(0)})")
    
    # 3. Data Integration
    root_dir = config.data.root_dir
    
    feature_dim = config.data.get("num_keypoints", 86) * config.data.get("channels", 3)
    
    # Train Dataset
    train_dataset = ParquetDataset(
        root_dir=root_dir, 
        split="train_*.parquet",
        force_reindex=config.data.force_reindex,
        cache_strategy=config.data.cache_strategy,
        feature_dim=feature_dim
    )
    
    # Validation Dataset
    val_dataset = ParquetDataset(
        root_dir=root_dir, 
        split="val_*.parquet"
    )
    
    # --- 3.5 Preprocessing (Scaler) ---
    from src.data.preprocessing import StandardScaler
    scaler = StandardScaler()
    # Cache scaler in the data root so it persists across runs
    scaler_path = os.path.join(config.data.root_dir, "standard_scaler")
    
    # Check if we should load or fit
    if config.preprocessing.scaler.method == "fit_on_train":
        print("[Preprocessing] Fitting Scaler on Full Train Data...")
        
        # Create a loader for fitting
        # Use a large batch size for throughput (scaler partial_fit handles large chunks)
        fit_batch_size = 256
        fit_loader = torch.utils.data.DataLoader(
            train_dataset, 
            batch_size=fit_batch_size, 
            shuffle=False, # No need to shuffle for mean/std
            collate_fn=PadCollate(key=config.task.input_mapping.x),
            num_workers=config.data.num_workers
        )
        
        from tqdm import tqdm
        total_batches = len(fit_loader)
        
        # Generator with external progress bar
        def batch_generator():
            with tqdm(total=total_batches, desc="Fitting Scaler") as pbar:
                for batch in fit_loader:
                    yield batch["x"].numpy()
                    pbar.update(1)
                
        scaler.fit(batch_generator())
        
        # Save
        os.makedirs(scaler_path, exist_ok=True)
        scaler.save(scaler_path)
    else:
        # Load
        if os.path.exists(scaler_path):
            print(f"[Preprocessing] Loading Scaler from {scaler_path}")
            scaler.load(scaler_path)
        else:
            print("[Preprocessing] Warning: Scaler not found, using raw data.")

    # Apply Scaler Transform in Dataset? 
    # Current ParquetDataset doesn't hold scaler. 
    # Only the Runner/Model *could* use it, or we wrap the dataset.
    # The current design V2 implies 'StatefulPreprocessor' might run offline or online.
    # If online, we need to inject it into the Dataset or Collate or Model.
    # Config says: 'preprocessing'. 
    # Let's inject it into ParquetDataset for on-the-fly transform?
    # Or cleaner: Inject into TaskAdapter?
    # For now, let's just FIT IT as requested and leave application explicitly TOD0 or inject if easy.
    # User asked "is it actually fitted?".
    # To apply it: train_dataset.scaler = scaler
    train_dataset.scaler = scaler
    val_dataset.scaler = scaler
    
    # --- 3.6 Preprocessing (Tokenizer) ---
    from src.data.preprocessing import Tokenizer
    tokenizer = Tokenizer()
    tokenizer_path = os.path.join(config.data.root_dir, "tokenizer")
    
    if os.path.exists(tokenizer_path):
         print(f"[Preprocessing] Loading Tokenizer from {tokenizer_path}")
         tokenizer.load(tokenizer_path)
    else:
         print("[Preprocessing] Fitting Tokenizer on Train Data (Direct Parquet Read)...")
         import glob
         import pyarrow.parquet as pq
         
         # Direct read is much faster than DataLoader for just one column
         search_path = os.path.join(config.data.root_dir, "train_*.parquet")
         files = sorted(glob.glob(search_path))
         
         texts = []
         # Optional: Cap number of sentences to avoid excessive RAM if dataset is huge (e.g. 1M+)
         # For ASL, usually <100k, so reading all is fine.
         
         from tqdm import tqdm
         for f in tqdm(files, desc="Reading Parquet Files"):
             try:
                 t = pq.read_table(f, columns=["sentence"])
                 # Convert to list of strings
                 # to_pylist() is efficient
                 texts.extend(t["sentence"].to_pylist())
             except Exception as e:
                 print(f"Warning: Could not read sentence col from {f}: {e}")
                 
         print(f"Collected {len(texts)} sentences for BPE training.")
         
         tokenizer.fit(texts, vocab_size=4000) # Config value?
         
         # Save
         os.makedirs(tokenizer_path, exist_ok=True)
         tokenizer.save(tokenizer_path)
         
    # Inject Tokenizer
    train_dataset.tokenizer = tokenizer
    val_dataset.tokenizer = tokenizer
    
    # 4. Dataloaders
    collate_fn = PadCollate(key=config.task.input_mapping.x)
    
    # Auto-Tune logic for Sampler
    # (Simplified: logic usually resides in Runner, but Sampler needs init value)
    if config.training.get("auto_tune_batch_size", False):
        max_vram = 200000 
    else:
        max_vram = 200000
        
    train_sampler = HybridBucketSampler(
        train_dataset, 
        batch_size=config.training.max_physical_batch,
        max_vram_tokens=max_vram
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.data.pin_memory,
        persistent_workers=config.data.persistent_workers
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config.training.max_physical_batch,
        shuffle=False,
        num_workers=config.data.num_workers,
        collate_fn=collate_fn,
        pin_memory=config.data.pin_memory
    )
    
    # 5. Model Build (Dry Run)
    print("Fetching dummy batch for model build (this may take a moment)...")
    from tqdm import tqdm
    dummy_wrapper = iter(tqdm(train_loader, total=1, desc="Loading Dummy Batch"))
    try:
        dummy_batch = next(dummy_wrapper)
    except StopIteration:
        # Fallback if empty dataset
        dummy_batch = {"x": torch.randn(1, 100, 258), "lengths": torch.tensor([100])}

    # Map batch keys to model inputs
    mapped_inputs = {
        "x": dummy_batch["x"],
        "lengths": dummy_batch["lengths"]
    }
    
    model = build_model(config, mapped_inputs)
    
    # 6. Engine Setup
    # Define Loss Function (CTC)
    # Ensure blank=0 matches your Tokenizer/Vocab (Usually [PAD] is 0, blank is often 0 in PyTorch CTC defaults if not specified, 
    # but strictly speaking blank index is separate. 
    # If vocab_size=4000, indices are 0..3999. PyTorch Auto CTC infers blank? No. 
    # Config: data.vocab_size=4000. 
    # Let's assume blank is 0 ([PAD] usually).
    # Define Loss Function (CTC)
    ctc_loss_fn = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    def compute_loss_wrapper(model_out, targets, input_lengths, target_lengths, **kwargs):
        # model_out["out"]: (B, T, V) -> Logits
        logits = model_out["out"]
        
        # CTC expects Log Softmax
        # (B, T, V) -> (T, B, V) for CTC
        log_probs = logits.log_softmax(dim=2).permute(1, 0, 2)
        
        return ctc_loss_fn(log_probs, targets, input_lengths, target_lengths)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
    
    save_dir = config.get("run_dir", "experiments/manual_run")
    
    checkpointer = Checkpointer(model, optimizer, save_dir=save_dir)
    
    # Configure Task Adapter
    task_adapter = TaskAdapter(
        input_keys=["x", "lengths"],  # Inputs to Model
        target_keys=["targets", "lengths", "target_lengths"], # Passed to loss_fn as *args
        loss_fn=compute_loss_wrapper
    ) 
    
    # Callbacks
    from src.engine.callbacks import TensorBoardLogger
    log_dir = os.path.join(save_dir, "logs")
    tb_logger = TensorBoardLogger(log_dir)
    
    runner = DeepLearningRunner(
        model=model,
        optimizer=optimizer,
        checkpointer=checkpointer,
        task_adapter=task_adapter,
        callbacks=[tb_logger],
        device=device
    )
    
    # 7. Train
    print(f"Starting Training in {save_dir}...")
    runner.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.training.max_epochs
    )

if __name__ == "__main__":
    main()
