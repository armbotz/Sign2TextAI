import pytest
import os
import tempfile
from src.engine.logger import UnifiedLogger

def test_multi_backend_dispatch(caplog):
    """
    Configure Console backend. Log a metric.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {"use_tensorboard": False}
        logger = UnifiedLogger(tmpdir, config)
        
        import logging
        with caplog.at_level(logging.INFO):
            logger.log_metrics({"acc": 0.9}, step=1)
            assert "Step 1" in caplog.text
            assert "acc: 0.9000" in caplog.text

def test_backend_failure_resilience():
    """
    Resilient to failure.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = UnifiedLogger(tmpdir, {})
        # Mock a backend to fail
        class FailBackend:
            def log_metrics(self, m, s): raise RuntimeError("Fail")
        
        logger.backends.append(FailBackend())
        # Should not crash
        logger.log_metrics({"test": 1.0}, step=0)
