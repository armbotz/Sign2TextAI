from src.data.augmentation.text import TextAugmentation

def test_word_dropout():
    """
    Input list of 10 tokens. Prob 0.5.
    Expect: Output list has fewer items.
    """
    config = {"word_dropout_prob": 0.5}
    aug = TextAugmentation(config)
    # Use large list for statistical stability
    tokens = list(range(10, 1010)) 
    output = aug.forward(tokens)
    
    assert len(output) < len(tokens)
    # With prob 0.5 on 1000 tokens, it's virtually impossible to get 0 or 1000
    assert 400 < len(output) < 600

def test_preserve_special_tokens():
    """
    Input includes [CLS] token ID. Prob 1.0 (drop everything).
    Expect: [CLS] token remains in output, others are dropped.
    """
    # Suppose 1 and 2 are special tokens (e.g., BOS, EOS)
    config = {"word_dropout_prob": 1.0, "special_token_ids": [1, 2]}
    aug = TextAugmentation(config)
    tokens = [1, 10, 11, 2]
    output = aug.forward(tokens)
    
    # 1 and 2 should be preserved, 10 and 11 dropped
    assert output == [1, 2]

def test_empty_avoidance():
    """
    If all tokens would be dropped, ensure at least one remains if input wasn't empty.
    """
    config = {"word_dropout_prob": 1.0}
    aug = TextAugmentation(config)
    tokens = [10, 11, 12]
    output = aug.forward(tokens)
    assert len(output) == 1
    assert output[0] in tokens
