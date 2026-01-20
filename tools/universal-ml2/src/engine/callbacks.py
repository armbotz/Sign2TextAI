import os
import torch
from torch.utils.tensorboard import SummaryWriter

class Callback:
    def on_train_start(self, runner): pass
    def on_epoch_start(self, runner): pass
    def on_epoch_end(self, runner): pass
    def on_train_end(self, runner): pass
    def on_batch_end(self, runner, loss_item): pass

class TensorBoardLogger(Callback):
    def __init__(self, log_dir):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)

    def on_batch_end(self, runner, loss_item):
        if runner.global_step % 10 == 0:
            self.writer.add_scalar("train/loss", loss_item, runner.global_step)
            # Log LR
            current_lr = runner.optimizer.param_groups[0]['lr']
            self.writer.add_scalar("train/lr", current_lr, runner.global_step)

    def on_epoch_end(self, runner):
        # Could log validation metrics here if we had them in runner
        pass

    def on_train_end(self, runner):
        self.writer.close()
