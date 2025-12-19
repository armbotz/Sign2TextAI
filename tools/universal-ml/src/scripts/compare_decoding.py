import sys
import argparse
import torch
from pathlib import Path
from tqdm import tqdm
import torch.nn.functional as F

# Add src to path
src_path = str(Path(__file__).resolve().parent.parent)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from core.engine import Engine
from utils.config import load_config
from data.asl import ASLDataProvider
from models.pytorch import PyTorchAdapter

def main():
    parser = argparse.ArgumentParser(description="Compare Greedy vs Beam Search Decoding")
    parser.add_argument("--config", type=str, required=True, help="Path to config file (e.g. tools/universal-ml/config/decoder_scratch_base.yaml)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (.ckpt)")
    parser.add_argument("--beam_widths", type=int, nargs="+", default=[3, 5], help="Beam widths to test")
    parser.add_argument("--limit", type=int, default=100, help="Limit number of validation samples to evaluate")
    
    args = parser.parse_args()
    
    # 1. Load Config & Model
    print(f"⚙️ Loading Config: {args.config}")
    config = load_config(args.config)
    
    # Handle Sweep Configs (Load Base)
    if 'sweep' in config:
        print(f"⚠️ Detected Sweep Config. Loading base_config: {config['sweep']['base_config']}")
        base_path = Path(args.config).parent.parent.parent / config['sweep']['base_config'] # Adjust relative path from sweep file?
        # Actually load_config handles paths relative to CWD usually
        config = load_config(config['sweep']['base_config'])

    # 2. Initialize Components
    print("📚 Loading Data Provider...")
    data_provider = ASLDataProvider(config)
    
    print("🔧 Initializing Model Adapter...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # We need steps_per_epoch for scheduler init, or dummy
    try:
        train_loader = data_provider.get_train_loader()
        steps_per_epoch = len(train_loader)
    except:
        steps_per_epoch = 100 # Mock
        
    model_adapter = PyTorchAdapter(config, device=device, steps_per_epoch=steps_per_epoch)
    
    # 3. Init Engine
    print("🚀 Initializing Engine...")
    engine = Engine(config, data_provider, model_adapter)
    
    # 4. Load Checkpoint
    print(f"📥 Loading Checkpoint: {args.checkpoint}")
    # Use adapter's load method which handles keys and weights_only=False
    engine.model.load(args.checkpoint)
    engine.model.model.eval()
    
    val_loader = data_provider.get_val_loader()
    
    # 5. Evaluation Loop
    greedy_bleu_sum = 0.0
    greedy_wer_sum = 0.0
    
    beam_bleu_sums = {bw: 0.0 for bw in args.beam_widths}
    beam_wer_sums = {bw: 0.0 for bw in args.beam_widths}
    
    count = 0
    
    print(f"🧪 Starting Evaluation (Limit: {args.limit} samples)...")
    
    with torch.no_grad():
        for batch in tqdm(val_loader):
            if count >= args.limit: break
            
            kps = batch['keypoints'].to(device)
            lengths = batch['lengths'].to(device)
            texts = batch['texts']
            
            B = kps.size(0)
            # Use Correct Tokens from tokenizer.json
            BOS_ID = engine.model.tokenizer.token_to_id("[BOS]")
            EOS_ID = engine.model.tokenizer.token_to_id("[EOS]")
            
            # Fallback (Just in case, though json confirms 2 and 3)
            if BOS_ID is None: BOS_ID = 2
            if EOS_ID is None: EOS_ID = 3
            
            # --- Greedy ---
            generated_greedy = engine.model.model.generate(kps, lengths, BOS_ID, EOS_ID, max_len=50)
            
            preds_greedy = []
            for i in range(B):
                ids = generated_greedy[i].tolist()
                if EOS_ID in ids: ids = ids[:ids.index(EOS_ID)]
                if ids and ids[0] == BOS_ID: ids = ids[1:]
                preds_greedy.append(engine.model.tokenizer.decode(ids))
                
            # Score Greedy
            try:
                g_bleu = engine.model.bleu(preds_greedy, [[t] for t in texts]).item()
                g_wer = engine.model.wer(preds_greedy, texts).item()
            except:
                g_bleu, g_wer = 0.0, 1.0

            greedy_bleu_sum += g_bleu * B
            greedy_wer_sum += g_wer * B
            
            # --- Beam Search ---
            for bw in args.beam_widths:
                generated_beam = engine.model.model.beam_search(kps, lengths, BOS_ID, EOS_ID, max_len=50, beam_width=bw)
                
                preds_beam = []
                for i in range(B):
                    ids = generated_beam[i].tolist()
                    if EOS_ID in ids: ids = ids[:ids.index(EOS_ID)]
                    if ids and ids[0] == BOS_ID: ids = ids[1:]
                    preds_beam.append(engine.model.tokenizer.decode(ids))
                    
                # Score Beam
                try:
                    b_bleu = engine.model.bleu(preds_beam, [[t] for t in texts]).item()
                    b_wer = engine.model.wer(preds_beam, texts).item()
                except:
                    b_bleu, b_wer = 0.0, 1.0
                    
                beam_bleu_sums[bw] += b_bleu * B
                beam_wer_sums[bw] += b_wer * B
            
            count += B
            
    # Results
    print("\n📊 --- RESULTS ---")
    print(f"Processed {count} samples.")
    
    avg_g_bleu = greedy_bleu_sum / count
    avg_g_wer = greedy_wer_sum / count
    print(f"🟢 Greedy: BLEU={avg_g_bleu:.4f}, WER={avg_g_wer:.4f}")
    
    for bw in args.beam_widths:
        avg_b_bleu = beam_bleu_sums[bw] / count
        avg_b_wer = beam_wer_sums[bw] / count
        diff_bleu = avg_b_bleu - avg_g_bleu
        print(f"🔵 Beam (W={bw}): BLEU={avg_b_bleu:.4f} (+{diff_bleu:.4f}), WER={avg_b_wer:.4f}")
        
    print("\n✅ Done.")

if __name__ == "__main__":
    main()
