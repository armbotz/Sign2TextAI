import pytest
import torch
from src.data.blocks.probe import ThroughputProbeBlock

def test_passthrough():
    """
    Pass data. Expect: Data returned identical.
    """
    config = {"log_interval": 2, "name": "TestProbe"}
    probe = ThroughputProbeBlock(config)
    
    data = torch.randn(5, 10)
    out = probe.process(data)
    
    assert torch.allclose(data, out)
    assert probe.count == 1

def test_logging_logic(caplog):
    import logging
    # Set level to INFO to capture our logs
    with caplog.at_level(logging.INFO):
        config = {"log_interval": 2, "name": "TestLog"}
        probe = ThroughputProbeBlock(config)
        
        probe.process(torch.randn(1))
        probe.process(torch.randn(1)) # Should log here
        
        assert "Throughput" in caplog.text
        assert "[TestLog]" in caplog.text
