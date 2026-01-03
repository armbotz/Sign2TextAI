import pytest
from src.core.registry import Registry, register

def test_registry_decoration():
    @register("test_component")
    class TestClass:
        pass

    assert "test_component" in Registry._REGISTRY
    assert Registry.get("test_component") == TestClass

def test_registry_get_error():
    with pytest.raises(KeyError):
        Registry.get("non_existent")

def test_duplicate_registration_error():
    # Save state
    original_registry = Registry._REGISTRY.copy()
    Registry._REGISTRY.clear()
    
    try:
        @register("dup")
        class A: pass

        with pytest.raises(ValueError):
            @register("dup")
            class B: pass
    finally:
        # Restore state
        Registry._REGISTRY = original_registry
