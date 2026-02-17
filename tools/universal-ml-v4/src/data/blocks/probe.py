import time
from typing import Any, Dict, Optional
from src.core.block import Block
from src.core.registry import register
import logging

logger = logging.getLogger(__name__)

@register("blocks", "ThroughputProbeBlock")
class ThroughputProbeBlock(Block):
    """
    A passthrough block that measures items/second.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.interval = config.get("log_interval", 100) # items
        self.name = config.get("name", "Probe")
        
        self.count = 0
        self.start_time = None
        self.last_log_time = None

    def process(self, data: Any) -> Any:
        """
        Update count/time. Log if interval passed. Return data unchanged.
        """
        if self.start_time is None:
            self.start_time = time.time()
            self.last_log_time = self.start_time
            
        self.count += 1
        
        # Determine how many items are in 'data'
        # If it's a batch (dict with tensors), use the first tensor's batch size
        batch_size = 1
        if isinstance(data, dict) and "keypoints" in data:
            batch_size = data["keypoints"].shape[0]
        
        if self.count % self.interval == 0:
            now = time.time()
            total_duration = now - self.start_time
            interval_duration = now - self.last_log_time
            
            # Throughput
            fps = self.interval / (interval_duration + 1e-9)
            avg_fps = self.count / (total_duration + 1e-9)
            
            logger.info(f"[{self.name}] Throughput: {fps:.2f} items/s (Avg: {avg_fps:.2f})")
            self.last_log_time = now
            
        return data

    def reset(self):
        self.count = 0
        self.start_time = None
        self.last_log_time = None
