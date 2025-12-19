from typing import Dict, Any, Union
import math

class ParamScheduler:
    """
    Manages time-dependent parameters based on configuration.
    Supports 'linear', 'step', 'cosine', and 'constant' modes.
    
    Config Format:
      training:
        scheduling:
          param_name:
            start: 0.5
            end: 0.1
            start_epoch: 5
            end_epoch: 20
            mode: "linear"
    """
    def __init__(self, config: Dict[str, Any]):
        self.schedules = {}
        
        # Parse config looking for 'scheduling' block
        scheduling_config = config.get('training', {}).get('scheduling', {})
        
        for param_name, rule in scheduling_config.items():
            self.schedules[param_name] = {
                'start': float(rule.get('start', 0.0)),
                'end': float(rule.get('end', 0.0)),
                'start_epoch': int(rule.get('start_epoch', 0)),
                'end_epoch': int(rule.get('end_epoch', 1)),
                'mode': rule.get('mode', 'linear')
            }
            print(f"📅 Scheduler registered for '{param_name}': {self.schedules[param_name]}")

    def get_value(self, param_name: str, current_epoch: int, default_value: float) -> float:
        """
        Calculates the value of a parameter for the current epoch.
        If no schedule exists, returns default_value.
        """
        if param_name not in self.schedules:
            return default_value
            
        rule = self.schedules[param_name]
        start_val = rule['start']
        end_val = rule['end']
        start_epoch = rule['start_epoch']
        end_epoch = rule['end_epoch']
        mode = rule['mode']
        
        # Before Start
        if current_epoch < start_epoch:
            return start_val
            
        # After End
        if current_epoch >= end_epoch:
            return end_val
            
        # During Schedule
        progress = (current_epoch - start_epoch) / max(1, (end_epoch - start_epoch))
        
        if mode == 'step':
            # Step usually means "Jump to End Value at Start Epoch"
            # But here "During Schedule" implies we already passed start_epoch.
            # So if we are here, we are at End Val? No, step usually implies a transition.
            # Let's define: Value is Start until start_epoch, then End.
            return end_val
            
        elif mode == 'linear':
            return start_val + (end_val - start_val) * progress
            
        elif mode == 'cosine':
            # Cosine decay: 0.5 * (1 + cos(pi * progress))
            # Maps 0 -> 1 to Start -> End
            cosine_progress = 0.5 * (1 + math.cos(math.pi * progress))
            # Wait, at progress=0 (start), cos(0)=1 -> 1.0. At progress=1 (end), cos(pi)=-1 -> 0.0
            # So this goes 1.0 -> 0.0
            return end_val + (start_val - end_val) * cosine_progress
            
        else:
            return default_value # Should not happen
