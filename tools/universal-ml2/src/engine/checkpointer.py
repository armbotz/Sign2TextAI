import torch
import os

class Checkpointer:
    """
    Manages saving/loading of model, optimizer, scheduler.
    """
    def __init__(self, model, optimizer=None, scheduler=None, save_dir="."):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

    def save(self, step, epoch, metric=None, filename=None):
        if filename is None:
            filename = f"checkpoint_step_{step}.pt"
            
        data = {
            "step": step,
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "metric": metric
        }
        if self.optimizer:
            data["optimizer_state_dict"] = self.optimizer.state_dict()
        if self.scheduler:
            data["scheduler_state_dict"] = self.scheduler.state_dict()
            
        # Torch save is not atomic by default, but writing to tmp then moving is good practice.
        # However, torch.save creates a single file.
        # We can implement atomic manually.
        
        path = os.path.join(self.save_dir, filename)
        tmp_path = path + ".tmp"
        
        torch.save(data, tmp_path)
        os.replace(tmp_path, path)
        
        # Update 'last'
        last_path = os.path.join(self.save_dir, "last.pt")
        # Copy? or hard link? or just save again? 
        # Saving again is safer but slower. 
        # For tests/MVP, simple copy via OS if needed, or save again.
        # Let's save again for simplicity or symlink on linux. Windows symlink needs admin.
        # We'll just write 'last' separately or copy bytes? 
        # Let's just save again for robustness on Windows.
        torch.save(data, last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    def load(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if self.optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return checkpoint
