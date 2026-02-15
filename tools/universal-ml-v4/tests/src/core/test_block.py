
import pytest
from src.core.block import Block

@pytest.mark.skip(reason="Implementation Step 3")
def test_instantiate_abstract():
    """
    Try to instantiate the base Block class directly.
    Expect: Raise TypeError (Abstract class).
    """
    with pytest.raises(TypeError):
        Block()
