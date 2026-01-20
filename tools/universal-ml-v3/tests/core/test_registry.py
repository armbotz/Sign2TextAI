import pytest
from src.core.registry import Registry

def test_registry_basic():
    """Test basic registration and retrieval."""
    reg = Registry("TEST")
    
    @reg.register()
    class MyClass:
        pass
        
    assert reg.get("MyClass") == MyClass
    assert isinstance(reg.create("MyClass"), MyClass)

def test_registry_custom_name():
    """Test registration with custom string name."""
    reg = Registry("TEST")
    
    @reg.register("CustomName")
    class MyClass:
        pass
        
    assert reg.get("CustomName") == MyClass

def test_duplicate_error():
    """Test that registering duplicate keys raises error."""
    reg = Registry("TEST")
    
    @reg.register("A")
    class A: pass
    
    with pytest.raises(ValueError):
        @reg.register("A")
        class B: pass

def test_not_found_error():
    """Test retrieving non-existent key."""
    reg = Registry("TEST")
    with pytest.raises(KeyError):
        reg.get("NonExistent")
