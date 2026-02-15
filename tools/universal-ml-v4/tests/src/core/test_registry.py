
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
