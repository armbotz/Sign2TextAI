
import os
from pathlib import Path
from typing import List, Union, Iterator
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors, trainers
from tokenizers.implementations import ByteLevelBPETokenizer

class BPETokenizer:
    """
    Wrapper around HuggingFace Tokenizers (Rust implementation).
    Uses ByteLevelBPE for robust handling of unknown characters.
    """
    def __init__(self, vocab_size: int = 1000, min_frequency: int = 2):
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        # Initialize an empty Tokenizer with BPE model
        # We start with a generic BPE model (empty)
        # However, ByteLevelBPETokenizer is a convenient pre-built pipeline
        self.tokenizer = ByteLevelBPETokenizer()
        
    def train_from_iterator(self, texts: Iterator[str]):
        """
        Trains the tokenizer on a stream of text data.
        """
        # Special tokens are crucial for Seq2Seq
        self.tokenizer.train_from_iterator(
            texts,
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            show_progress=True,
            special_tokens=[
                "<pad>",
                "<sos>",
                "<eos>",
                "<unk>"
            ]
        )
        
    def save(self, path: Union[str, Path]):
        """
        Saves the tokenizer to a single JSON file.
        """
        self.tokenizer.save(str(path))
        
    def load(self, path: Union[str, Path]):
        """
        Loads a trained tokenizer from a JSON file.
        """
        self.tokenizer = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        """
        Encodes text to IDs.
        """
        # We might want to add default post-processing for BOS/EOS here if not handled by Tokenizer settings
        # For now, raw encoding.
        return self.tokenizer.encode(text).ids

    def decode(self, ids: List[int]) -> str:
        """
        Decodes IDs to text.
        """
        return self.tokenizer.decode(ids)
        
    @property
    def vocab_size_actual(self) -> int:
        return self.tokenizer.get_vocab_size()
