import random
from typing import List, Dict, Any, Optional

class TextAugmentation:
    """
    Applies augmentation to token sequences (Word Dropout, Token Masking). 
    Preserves special tokens.
    """
    def __init__(self, config: Dict[str, Any]):
        self.word_dropout_prob = config.get("word_dropout_prob", 0.0)
        self.special_token_ids = config.get("special_token_ids", [])

    def forward(self, token_ids: List[int]) -> List[int]:
        """
        Randomly remove tokens with probability word_dropout_prob. 
        NEVER touch tokens in special_token_ids.
        """
        if self.word_dropout_prob <= 0:
            return token_ids
            
        new_ids = []
        for tid in token_ids:
            if tid in self.special_token_ids:
                new_ids.append(tid)
            elif random.random() > self.word_dropout_prob:
                new_ids.append(tid)
                
        # Ensure we don't return an empty list if it wasn't empty
        if not new_ids and token_ids:
            # Keep at least one non-special token if possible, 
            # or just one special token if that's all there was
            return [random.choice(token_ids)]
            
        return new_ids
