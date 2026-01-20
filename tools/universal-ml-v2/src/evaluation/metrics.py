from . import Metric
from typing import List
import re

class Accuracy(Metric):
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.correct = 0
        self.total = 0
        
    def update(self, references: List[str], predictions: List[str]):
        if not references or not predictions: return
        self.correct += sum([1 for r, p in zip(references, predictions) if r == p])
        self.total += len(references)
        
    def compute(self) -> float:
        return self.correct / self.total if self.total > 0 else 0.0

class WER(Metric):
    """
    Word Error Rate using Levenshtein Distance logic.
    Computes Corpus WER: Sum(Dist) / Sum(RefLen)
    """
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.total_dist = 0
        self.total_words = 0
        
    def update(self, references: List[str], predictions: List[str]):
        for r, p in zip(references, predictions):
             r_words = r.split()
             p_words = p.split()
             
             if not r_words and not p_words:
                 dist = 0
                 ref_len = 0 # Or 1? If both empty, perfect match. 
                 # Usually ignore empty refs in normalization generally, but if matching empty, distance is 0.
             elif not r_words:
                 dist = len(p_words) # Insertion
                 ref_len = 0
             else:
                 dist = self._levenshtein(r_words, p_words)
                 ref_len = len(r_words)
                 
             self.total_dist += dist
             self.total_words += ref_len

    def compute(self) -> float:
        return self.total_dist / self.total_words if self.total_words > 0 else 0.0 # Or 1.0 if dist > 0?

    def _levenshtein(self, r: List[str], p: List[str]) -> int:
        """
        DP implementation of Levenshtein.
        """
        n = len(r)
        m = len(p)
        
        # Matrix (n+1) x (m+1)
        # Row 0: 0..m
        # Col 0: 0..n
        
        # Optimization: use 2 rows
        prev_row = list(range(m + 1))
        curr_row = [0] * (m + 1)
        
        for i in range(1, n + 1):
            curr_row[0] = i
            for j in range(1, m + 1):
                cost = 0 if r[i-1] == p[j-1] else 1
                curr_row[j] = min(
                    curr_row[j-1] + 1,       # Insertion
                    prev_row[j] + 1,         # Deletion
                    prev_row[j-1] + cost     # Substitution
                )
            prev_row = list(curr_row)
            
        return prev_row[m]
