import torch
import torch.distributed as dist
from typing import Dict

class Dist:
    """
    Abstractions for Distributed Data Parallel (DDP).
    """

    @staticmethod
    def is_dist_avail_and_initialized() -> bool:
        if not dist.is_available():
            return False
        if not dist.is_initialized():
            return False
        return True

    @staticmethod
    def get_world_size() -> int:
        if not Dist.is_dist_avail_and_initialized():
            return 1
        return dist.get_world_size()

    @staticmethod
    def get_rank() -> int:
        if not Dist.is_dist_avail_and_initialized():
            return 0
        return dist.get_rank()

    @staticmethod
    def is_main_process() -> bool:
        return Dist.get_rank() == 0

    @staticmethod
    def reduce_dict(input_dict: Dict[str, float], average: bool = True) -> Dict[str, float]:
        """
        Reduce the values in the dictionary from all processes so that all processes
        have the averaged results. Returns a dictionary with the same fields.
        """
        world_size = Dist.get_world_size()
        if world_size < 2:
            return input_dict

        with torch.no_grad():
            names = []
            values = []
            # Sort keys for consistent order
            for k in sorted(input_dict.keys()):
                names.append(k)
                values.append(input_dict[k])
            
            values = torch.stack([torch.tensor(v, dtype=torch.float32, device='cuda') for v in values])
            dist.all_reduce(values)
            
            if average:
                values /= world_size
            
            # Pack back into dict
            reduced_dict = {k: v.item() for k, v in zip(names, values)}
            return reduced_dict
