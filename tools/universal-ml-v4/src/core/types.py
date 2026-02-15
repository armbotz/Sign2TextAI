from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Union
import torch

@dataclass
class VideoMetadata:
    video_path: str
    gloss: str
    split: str
    signer_id: Optional[str] = None
    fps: Optional[float] = None
    num_frames: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Sample:
    keypoints: torch.Tensor  # Expected shape: (Time, Nodes, Channels)
    text: str
    tokens: Optional[List[int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class Batch:
    keypoints: torch.Tensor  # Expected shape: (Batch, Time, Nodes, Channels)
    tokens: torch.Tensor     # Expected shape: (Batch, SequenceLength)
    metadata: List[Dict[str, Any]]

def validate_sample(data: Any) -> bool:
    """
    Check if a dictionary or object matches the expected Sample schema.
    """
    if isinstance(data, Sample):
        return True
    
    if isinstance(data, dict):
        required_keys = {"keypoints", "text"}
        if not required_keys.issubset(data.keys()):
            return False
        
        if not isinstance(data["keypoints"], torch.Tensor):
            return False
            
        if not isinstance(data["text"], str):
            return False
            
        return True
        
    return False
