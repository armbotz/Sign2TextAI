import os
from pathlib import Path
from typing import List, Union, Iterator, Optional
from tokenizers import Tokenizer
from tokenizers.implementations import ByteLevelBPETokenizer
from transformers import AutoTokenizer

class BPETokenizer:
    """
    Wrapper around HuggingFace Tokenizers.
    Supports both training from scratch (ByteLevelBPE) and loading pre-trained (AutoTokenizer).
    """
    def __init__(self, vocab_size: int = 1000, min_frequency: int = 2, pretrained_model: Optional[str] = None):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.pretrained_model = pretrained_model
        
        if self.pretrained_model:
            # Load pre-trained
            print(f"Loading pre-trained tokenizer: {self.pretrained_model}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.pretrained_model)
        else:
            # Initialize empty for training
            self.tokenizer = ByteLevelBPETokenizer()
        
    def train_from_iterator(self, texts: Iterator[str]):
        """
        Trains the tokenizer on a stream of text data.
        Only valid if NOT using a pre-trained model.
        """
        if self.pretrained_model:
             print("Skipping training for pre-trained tokenizer.")
             return

        if isinstance(self.tokenizer, ByteLevelBPETokenizer):
             self.tokenizer.train_from_iterator(
                texts,
                vocab_size=self.vocab_size,
                min_frequency=self.min_frequency,
                show_progress=True,
                special_tokens=["<pad>", "<sos>", "<eos>", "<unk>"]
            )
        else:
             print("Current tokenizer instance does not support training from iterator.")
        
    def save(self, path: Union[str, Path]):
        """
        Saves the tokenizer.
        """
        if self.pretrained_model:
             self.tokenizer.save_pretrained(str(Path(path).parent))
        else:
             self.tokenizer.save(str(path))
        
    def load(self, path: Union[str, Path]):
        """
        Loads a tokenizer.
        """
        # If loading from local file/dir
        try:
             self.tokenizer = AutoTokenizer.from_pretrained(str(Path(path).parent))
        except:
             # Fallback to pure tokenizer load if not a transformer directory
             from tokenizers import Tokenizer
             self.tokenizer = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        """
        Encodes text to IDs.
        """
        if self.pretrained_model or isinstance(self.tokenizer, (AutoTokenizer, type(AutoTokenizer.from_pretrained("bert-base-uncased")))):
             # Transformers tokenizer
             return self.tokenizer.encode(text, add_special_tokens=False) # Manage special tokens explicitly if needed?
        else:
             # Generic BPE
             return self.tokenizer.encode(text).ids

    def decode(self, ids: List[int]) -> str:
        """
        Decodes IDs to text.
        """
        return self.tokenizer.decode(ids)
        
    @property
    def vocab_size_actual(self) -> int:
        return self.tokenizer.vocab_size if hasattr(self.tokenizer, "vocab_size") else self.tokenizer.get_vocab_size()
