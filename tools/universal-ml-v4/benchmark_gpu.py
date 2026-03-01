import torch, time
from src.core.config import Config
from omegaconf import OmegaConf
from src.model.builder import ModelBuilder
import sys

def run_benchmark():
    torch.cuda.empty_cache()
    cfg = OmegaConf.load('config/asl_signnet_v8.yaml')
    config = Config(**OmegaConf.to_container(cfg, resolve=True))
    
    # Check max channels in input
    in_channels = config.data.input_shape[-1]
    
    print(f"Building Model (Input Channels: {in_channels})...")
    m = ModelBuilder().build_model(config.model.model_dump(), config.data.input_shape).cuda().eval()
    
    batch_size = 32
    seq_len = 100
    
    print(f"Generating Mock Batch: B={batch_size}, T={seq_len}")
    dummy = torch.randn(batch_size, seq_len, 86, in_channels).cuda()
    
    print("Warming up GPU...")
    # Add an optimizer
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    
    target = torch.randn(batch_size, 2731).cuda()
    
    for _ in range(5):
        optimizer.zero_grad()
        out = m(dummy)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
        
    print("Running 50 FULL training passes (Forward + Backward + Optim)...")
    t0 = time.perf_counter()
    for _ in range(50):
        optimizer.zero_grad()
        out = m(dummy)
        loss = loss_fn(out, target)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
        
    elapsed = time.perf_counter() - t0
    print(f"Total time for 50 passes: {elapsed:.3f} sec")
    print(f"Time per step: {elapsed/50:.4f} sec | {(elapsed/50)*1000:.1f} ms")

if __name__ == "__main__":
    run_benchmark()
