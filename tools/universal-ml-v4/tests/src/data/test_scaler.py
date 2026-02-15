# Tests for Module: Welford Scaler Logic


def test_transform_before_fit():
    """
    Call transform immediately after init.
    Expect: Raise RuntimeError.
    """
    # TODO: Write test
    assert False, "Test not implemented"


def test_constant_value_handling():
    """
    Fit on [5, 5, 5] (Variance=0). Transform [5].
    Expect: Result is 0 (or close), no NaN/Inf.
    """
    # TODO: Write test
    assert False, "Test not implemented"
