from . import Metric
from typing import List
import re

class Accuracy(Metric):
    def compute(self, references: List[str], predictions: List[str]) -> float:
        if not references or not predictions:
            return 0.0
        
        correct = sum([1 for r, p in zip(references, predictions) if r == p])
        return correct / len(references)

class WER(Metric):
    """
    Word Error Rate using Levenshtein Distance logic.
    """
    def compute(self, references: List[str], predictions: List[str]) -> float:
        if not references:
            # If nothing to evaluate against, is it 0 error or 100?
            # Standard: if predictions are also empty -> 0. Else 1.0
            if not any(predictions): return 0.0
            return 1.0

        total_wer = 0.0
        count = 0 
        
        for r, p in zip(references, predictions):
             r_words = r.split()
             p_words = p.split()
             
             if not r_words and not p_words:
                 wer = 0.0
             elif not r_words:
                 wer = 1.0 # Insertion error for everything
             else:
                 dist = self._levenshtein(r_words, p_words)
                 wer = dist / len(r_words)
                 
             total_wer += wer
             count += 1
             
        return total_wer / count if count > 0 else 0.0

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
