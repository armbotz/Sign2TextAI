
import pytest

@pytest.mark.skip(reason="Implementation Step 3")
def test_instantiate_sample():
    """
    Create a Sample object with valid data.
    Expect: Success.
    """
    pass

@pytest.mark.skip(reason="Implementation Step 3")
def test_validate_schema_mismatch():
    """
    Pass a dict missing required keys to validate_sample.
    Expect: Return False or raise TypeError.
    """
    pass
