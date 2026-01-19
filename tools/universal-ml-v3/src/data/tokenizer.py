
from typing import List, Dict
import json
from pathlib import Path

class SimpleTokenizer:
    def __init__(self, vocab: Dict[str, int] = None):
        self.vocab = vocab or {}
        self.rev_vocab = {v: k for k, v in self.vocab.items()} if vocab else {}
        self.pad_token = "<pad>"
        self.sos_token = "<sos>"
        self.eos_token = "<eos>"
        self.unk_token = "<unk>"
        
    def build_vocab(self, texts: List[str], max_size: int = None):
        """
        Builds char-level vocab from texts.
        """
        chars = set()
        for t in texts:
            chars.update(t)
            
        sorted_chars = sorted(list(chars))
        
        # Specials
        tokens = [self.pad_token, self.sos_token, self.eos_token, self.unk_token] + sorted_chars
        
        self.vocab = {t: i for i, t in enumerate(tokens)}
        self.rev_vocab = {i: t for t, i in self.vocab.items()}
        
    def save(self, path: Path):
        with open(path, "w") as f:
            json.dump(self.vocab, f, indent=2)
            
    def load(self, path: Path):
        with open(path, "r") as f:
            self.vocab = json.load(f)
        self.rev_vocab = {v: k for k, v in self.vocab.items()}
        
    def encode(self, text: str) -> List[int]:
        res = [self.vocab.get(self.sos_token)]
        for c in text:
            res.append(self.vocab.get(c, self.vocab.get(self.unk_token)))
        res.append(self.vocab.get(self.eos_token))
        return res

    def decode(self, indices: List[int]) -> str:
        res = []
        for idx in indices:
            token = self.rev_vocab.get(idx, "")
            if token in [self.pad_token, self.sos_token, self.eos_token]:
                continue
            res.append(token)
        return "".join(res)
