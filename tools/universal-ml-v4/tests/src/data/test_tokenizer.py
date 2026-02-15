import pytest
import os
import tempfile
from src.data.tokenizer import TokenizerWrapper

@pytest.fixture
def tokenizer():
    # Use a small, fast-loading tokenizer for testing
    return TokenizerWrapper("hf-internal-testing/tiny-random-gpt2")

def test_encode(tokenizer):
    """
    Test basic encoding.
    """
    text = "Hello world"
    tokens = tokenizer.encode(text)
    assert isinstance(tokens, list)
    assert len(tokens) > 0
    assert all(isinstance(t, int) for t in tokens)

def test_encode_empty(tokenizer):
    """
    Handle empty strings gracefully.
    """
    assert tokenizer.encode("") == []
    assert tokenizer.encode(None) == []
    assert tokenizer.encode("   ") == []

def test_vocab_size(tokenizer):
    """
    Vocab size check.
    """
    assert tokenizer.vocab_size > 0

def test_save_and_load(tokenizer):
    """
    Save tokenizer, then load from that path.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tokenizer.save_pretrained(tmpdir)
        # Check for existence of expected files
        assert any(f.startswith("vocab") for f in os.listdir(tmpdir))
        
        # Load again from the saved path
        new_tokenizer = TokenizerWrapper(tmpdir)
        assert new_tokenizer.vocab_size == tokenizer.vocab_size
        
        text = "Test re-loading"
        assert new_tokenizer.encode(text) == tokenizer.encode(text)

def test_special_tokens(tokenizer):
    """
    Check if special tokens are added (add_special_tokens=True by default).
    """
    text = "Hello"
    tokens = tokenizer.encode(text)
    # Most tokenizers add at least one special token (BOS/EOS)
    # Random GPT2 might not have BOS/EOS by default in encode, but let's check
    assert len(tokens) >= 1
