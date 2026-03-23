
import pytest
from src.core.registry import register, get, list_keys, RegistryError

def test_duplicate_registration_error():
    """
    Register 'MyClass' twice.
    Expect: Raise RegistryError on second attempt.
    """
    class MyClass: pass

    register("test_reg", "MyClass", MyClass)
    
    with pytest.raises(RegistryError):
        register("test_reg", "MyClass", MyClass, exist_ok=False)

def test_registration_success():
    class ValidClass: pass
    register("test_reg_success", "ValidClass", ValidClass)
    assert get("test_reg_success", "ValidClass") == ValidClass

def test_get_missing_key():
    """
    Try to get 'NonExistentClass'.
    Expect: Raise KeyError with helpful message.
    """
    with pytest.raises(KeyError):
        get("test_reg_missing", "NonExistentClass")

def test_list_registry_keys():
    """
    Register A and B. Call list_keys.
    Expect: Return ['A', 'B'].
    """
    class A: pass
    class B: pass
    
    reg_name = "test_list"
    register(reg_name, "A", A)
    register(reg_name, "B", B)
    
    keys = list_keys(reg_name)
    assert "A" in keys
    assert "B" in keys
    assert len(keys) == 2

def test_auto_discovery():
    """
    Test that auto_discover finds and imports modules in a directory.
    """
    import sys
    import shutil
    import os
    from src.core.registry import auto_discover, get

    # Create a dummy package structure
    dummy_pkg = "dummy_pkg_for_test"
    os.makedirs(dummy_pkg, exist_ok=True)
    with open(os.path.join(dummy_pkg, "__init__.py"), "w") as f:
        f.write("")
    
    with open(os.path.join(dummy_pkg, "module.py"), "w") as f:
        f.write("""
from src.core.registry import register
@register("test_auto", "AutoDiscoverClass")
class AutoDiscoverClass: pass
""")
    
    # Add valid src root to auto_discover
    # We need to make sure the CWD is in sys.path so importlib can find dummy_pkg
    sys.path.insert(0, os.getcwd())
    
    try:
        auto_discover(os.getcwd(), pattern="dummy_pkg_for_test")
        
        # Check if registered
        cls = get("test_auto", "AutoDiscoverClass")
        assert cls.__name__ == "AutoDiscoverClass"
    finally:
        # Cleanup
        if os.path.exists(dummy_pkg):
            shutil.rmtree(dummy_pkg)
        sys.path.pop(0)
