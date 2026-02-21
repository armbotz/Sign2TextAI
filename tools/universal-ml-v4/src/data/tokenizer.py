from transformers import AutoTokenizer
import os
import json
from typing import List, Dict, Any, Optional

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
        if not text or (isinstance(text, str) and not text.strip()):
            return []
        return self.tokenizer.encode(text, add_special_tokens=True)

    def save_pretrained(self, path: str):
        self.tokenizer.save_pretrained(path)

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

class GlossTokenizer:
    """
    Simple Word-to-ID mapping for isolated sign recognition.
    """
    def __init__(self, vocab: Optional[Dict[str, int]] = None):
        self.vocab = vocab or {"<PAD>": 0, "<UNK>": 1}
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def encode(self, text: str) -> List[int]:
        """
        Splits text by whitespace and maps words to IDs.
        """
        if not text:
            return []
        
        words = text.strip().split()
        return [self.vocab.get(word, self.vocab["<UNK>"]) for word in words]

    def decode(self, token_ids: List[int]) -> str:
        return " ".join([self.inv_vocab.get(tid, "<UNK>") for tid in token_ids])

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self.vocab, f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path, 'r') as f:
            vocab = json.load(f)
        return cls(vocab)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)
