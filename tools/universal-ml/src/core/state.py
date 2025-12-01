from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass
class TrainerState:
    """
    Tracks the global state of the training process.
    This object is serializable and used for checkpointing.
    """
    epoch: int = 0
    global_step: int = 0
    best_metrics: Dict[str, float] = field(default_factory=dict)
    current_metrics: Dict[str, float] = field(default_factory=dict)
    
    # Configuration used for this run
    config: Dict[str, Any] = field(default_factory=dict)
    
    def update_metric(self, name: str, value: float, maximize: bool = False) -> bool:
        """
        Updates a metric and returns True if it's a new best.
        """
        self.current_metrics[name] = value
        
        current_best = self.best_metrics.get(name, float('-inf') if maximize else float('inf'))
        
        is_best = False
        if maximize:
            if value > current_best:
                is_best = True
        else:
            if value < current_best:
                is_best = True
                
        if is_best:
            self.best_metrics[name] = value
            
        return is_best
