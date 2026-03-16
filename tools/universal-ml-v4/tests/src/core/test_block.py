import pytest
from src.core.block import Block, PipelineBlock

class MockBlock(Block):
    def process(self, data: int) -> int:
        return data + 1

def test_instantiate_abstract():
    """
    Try to instantiate the base Block class directly.
    Expect: Raise TypeError (Abstract class).
    """
    with pytest.raises(TypeError):
        Block()

def test_block_configure():
    config = {"param": "value"}
    block = MockBlock(config)
    assert block.config == config

def test_pipeline_block():
    """
    Test PipelineBlock chaining.
    """
    b1 = MockBlock({})
    b2 = MockBlock({})
    pipeline = PipelineBlock({}, [b1, b2])
    
    result = pipeline.process(10)
    assert result == 12  # 10 + 1 + 1

def test_pipeline_state():
    class StatefulBlock(Block):
        def process(self, data): return data
        def get_state(self): return {"val": 42}
    
    b1 = StatefulBlock({})
    b2 = MockBlock({})
    pipeline = PipelineBlock({}, [b1, b2])
    
    state = pipeline.get_state()
    assert "block_0" in state
    assert state["block_0"] == {"val": 42}
    assert "block_1" not in state
