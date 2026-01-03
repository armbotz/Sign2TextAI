import pytest
import os
import shutil
from src.core.io_manager import IOManager
from src.engine.logger import Logger

def test_io_manager_creation(tmp_path):
    # Should create structure: experiments/name/id
    manager = IOManager("test_exp", "run_1", root_dir=str(tmp_path))
    
    assert os.path.exists(manager.run_dir)
    assert os.path.exists(manager.ckpt_dir)
    assert os.path.exists(manager.log_dir)

def test_logger_interface():
    # Concrete mock
    class MockLogger(Logger):
        def __init__(self, log_dir):
            super().__init__(log_dir)
            self.logged = {}
        
        def log_metrics(self, metrics, step):
            self.logged[step] = metrics
            
    l = MockLogger("logs")
    l.log_metrics({"acc": 0.9}, step=1)
    
    assert l.logged[1]["acc"] == 0.9
