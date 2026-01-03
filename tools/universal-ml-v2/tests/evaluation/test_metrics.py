import pytest
import torch
from src.evaluation.metrics import WER, Accuracy

def test_wer_metric():
    wer = WER()
    
    # Perfect match
    score = wer.compute(["hello world"], ["hello world"])
    assert score == 0.0
    
    # Complete mismatch (Substitution/Insertion/Deletion)
    # Ref: "cat" -> Pred: "dog" (Sub=1) -> WER = 1/1 = 1.0
    score = wer.compute(["cat"], ["dog"])
    assert score == 1.0
    
    # 50% Error
    # Ref: "a b" -> Pred: "a" (Del=1) -> WER = 1/2 = 0.5
    score = wer.compute(["a b"], ["a"])
    assert score == 0.5

def test_wer_empty_strings():
    wer = WER()
    
    # Empty Ref, Empty Pred -> 0 error (perfect)
    score = wer.compute([""], [""])
    assert score == 0.0
    
    # Empty Ref, Non-Empty Pred -> 1.0 (All insertions)? 
    # Technically WER = Len(Pred) / 0 -> Inf. 
    # Constraint: Handle safely. Standard practice: return 1.0 or actual insertion count?
    # Usually metric aggregators default to 100% error if ref is empty but pred is not.
    score = wer.compute([""], ["a"])
    assert score == 1.0
    
    # Non-Empty Ref, Empty Pred -> All Deletions -> WER = 1.0
    score = wer.compute(["a"], [""])
    assert score == 1.0

def test_accuracy_metric():
    acc = Accuracy()
    # Mock token usage if needed, or string match?
    # Simple string equality for now.
    score = acc.compute(["a", "b"], ["a", "c"])
    assert score == 0.5
