from typing import Dict, Any, List, Optional
from src.core.block import Block
from src.core.registry import register
from src.data.tokenizer import TokenizerWrapper

@register("blocks", "TokenizerBlock")
class TokenizerBlock(Block):
    """
    Wraps a HuggingFace Tokenizer to convert text strings into integer token IDs.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get("model_name")
        if not self.model_name:
            raise ValueError("TokenizerBlock requires 'model_name' in config.")
        self.tokenizer = TokenizerWrapper(self.model_name)

    def process(self, text: str) -> List[int]:
        """
        Tokenize input text. Return list of token IDs.
        """
        return self.tokenizer.encode(text)

    def get_state(self) -> Dict[str, Any]:
        """
        Return {'vocab_size': N, 'model_name': str}.
        """
        return {
            "vocab_size": self.tokenizer.vocab_size,
            "model_name": self.model_name
        }

    def load_state(self, state: Dict[str, Any]):
        # Tokenizer typically loads from model_name in init, 
        # but we could support loading from a specific path if provided in state.
        pass
