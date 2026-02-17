import pytest
from src.data.blocks.text import TokenizerBlock

def test_tokenize_string():
    """
    Input 'Hello world'.
    Expect: Return list of integers.
    """
    config = {"model_name": "hf-internal-testing/tiny-random-gpt2"}
    block = TokenizerBlock(config)
    tokens = block.process("Hello world")
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    assert all(isinstance(t, int) for t in tokens)

def test_vocab_size_check():
    """
    Call get_state().
    Expect: Return correct vocab size for the model.
    """
    config = {"model_name": "hf-internal-testing/tiny-random-gpt2"}
    block = TokenizerBlock(config)
    state = block.get_state()
    assert state["vocab_size"] > 0
    assert state["model_name"] == config["model_name"]
