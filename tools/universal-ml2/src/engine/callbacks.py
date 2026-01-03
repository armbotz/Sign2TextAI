import torch
import gc

class Callback:
    def on_train_start(self, runner): pass
    def on_epoch_start(self, runner): pass
    def on_epoch_end(self, runner): pass
    def on_train_end(self, runner): pass

class OOMGuard:
    """
    Not strictly a Callback, but a helper for the Runner loop.
    """
    def handle_oom(self):
        # 1. Clear Cache
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        print("[OOMGuard] Caught OOM. Cache cleared. Signaling retry.")
        return True

class CheckpointCallback(Callback):
    def __init__(self, checkpointer):
        self.checkpointer = checkpointer

    def on_epoch_end(self, runner):
        self.checkpointer.save(
            step=runner.global_step,
            epoch=runner.epoch,
            metric=runner.latest_metric
        )
