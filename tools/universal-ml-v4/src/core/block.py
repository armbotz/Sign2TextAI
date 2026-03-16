from typing import Any, Dict, List, Optional
from abc import ABC, abstractmethod

class Block(ABC):
    """
    The base class for all Data Pipeline Cells.
    Defines the contract for initialization, processing, and state management.
    """
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        if self.config:
            self.configure(self.config)

    def configure(self, config: Dict):
        """
        Configure the block with a dictionary. 
        Subclasses can override this to perform Pydantic validation.
        """
        self.config = config

    @abstractmethod
    def process(self, data: Any) -> Any:
        """
        Abstract method. Transform input data and return output.
        """
        pass

    def get_state(self) -> Dict[str, Any]:
        """
        Return any learnable state (e.g., vocab, mean/std). 
        Default returns empty dict.
        """
        return {}

    def load_state(self, state: Dict[str, Any]):
        """
        Load learnable state.
        """
        pass

class PipelineBlock(Block):
    """
    A special Block that holds a list of Blocks and passes data sequentially.
    """
    def __init__(self, config: Dict, blocks: List[Block]):
        super().__init__(config)
        self.blocks = blocks

    def process(self, data: Any) -> Any:
        for block in self.blocks:
            data = block.process(data)
        return data

    def get_state(self) -> Dict[str, Any]:
        state = {}
        for i, block in enumerate(self.blocks):
            block_state = block.get_state()
            if block_state:
                state[f"block_{i}"] = block_state
        return state

    def load_state(self, state: Dict[str, Any]):
        for i, block in enumerate(self.blocks):
            block_key = f"block_{i}"
            if block_key in state:
                block.load_state(state[block_key])
