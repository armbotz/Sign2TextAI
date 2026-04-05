from transformers import AutoTokenizer
import os
import json
from typing import List, Dict, Any, Optional

# Module-level cache for singletons
_TOKENIZER_CACHE: Dict[str, Any] = {}

def get_tokenizer(model_name: str) -> 'TokenizerWrapper':
    """
    Singleton-style factory for tokenizers.
    Reuses existing instances from _TOKENIZER_CACHE.
    """
    if model_name not in _TOKENIZER_CACHE:
        _TOKENIZER_CACHE[model_name] = TokenizerWrapper(model_name)
    return _TOKENIZER_CACHE[model_name]

class TokenizerWrapper:
    """
    Wraps HuggingFace Tokenizers. Handles persistence and special tokens.
    Automatically caches locally to support offline runs.
    """
    def __init__(self, model_name: str):
        self.model_name = model_name
        
        # Local cache path based on model name
        cache_dir = os.path.join("data", "cache", "tokenizers", model_name.replace("/", "_"))
        
        if os.path.exists(cache_dir):
            # Load from offline cache
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(cache_dir, local_files_only=True)
            except Exception as e:
                # Fallback if cache is corrupted
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.tokenizer.save_pretrained(cache_dir)
        else:
            # First-time download
            os.makedirs(cache_dir, exist_ok=True)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.tokenizer.save_pretrained(cache_dir)
        
        # [v022] Add distinct special tokens to resolve Triple Collision (BOS=EOS=0)
        # Adding them to the end of the base vocabulary (SmolLM2 base: 49152 tokens)
        special_tokens_dict = {'additional_special_tokens': ['<pad>', '<bos>', '<eos>']}
        self.tokenizer.add_special_tokens(special_tokens_dict)
        
        # Force the assigned IDs to these specific roles
        self.tokenizer.pad_token = '<pad>'
        self.tokenizer.bos_token = '<bos>'
        self.tokenizer.eos_token = '<eos>'

    def encode(self, text: str) -> List[int]:
        if not text or (isinstance(text, str) and not text.strip()):
            return []
        return self.tokenizer.encode(text, add_special_tokens=True)

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def save_pretrained(self, path: str):
        self.tokenizer.save_pretrained(path)

    @property
    def vocab_size(self) -> int:
        return len(self.tokenizer)

    @property
    def bos_token_id(self) -> int:
        return self.tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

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
