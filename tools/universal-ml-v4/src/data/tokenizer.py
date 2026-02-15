from transformers import AutoTokenizer
import os
from typing import List

class TokenizerWrapper:
    """
    Wraps HuggingFace Tokenizers. Handles persistence and special tokens.
    """
    def __init__(self, model_name: str):
        """
        Load HF tokenizer.
        """
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

    def encode(self, text: str) -> List[int]:
        """
        Encode text. Handle empty strings gracefully.
        """
        if not text or (isinstance(text, str) and not text.strip()):
            return []
        return self.tokenizer.encode(text, add_special_tokens=True)

    def save_pretrained(self, path: str):
        """
        Save tokenizer artifacts (vocab.json, merges.txt) to disk.
        """
        self.tokenizer.save_pretrained(path)

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)
