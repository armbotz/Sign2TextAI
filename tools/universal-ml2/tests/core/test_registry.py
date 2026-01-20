import pytest
import os
import sys

# Ensure src is in path BEFORE importing from it
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))

from src.core.registry import Registry, register, get, build, import_all_modules

def test_manual_registration():
    """Test manual registration using the decorator."""
    @register
    class DummyClass:
        def __init__(self, x=10):
            self.x = x

    assert get("DummyClass") == DummyClass
    assert "DummyClass" in Registry._registry

def test_build():
    """Test building an object from the registry."""
    @register
    class BuilderTest:
        def __init__(self, a, b=2):
            self.a = a
            self.b = b

    obj = build("BuilderTest", a=5, b=20)
    assert isinstance(obj, BuilderTest)
    assert obj.a == 5
    assert obj.b == 20

def test_missing_component():
    """Test error handling for missing components."""
    with pytest.raises(KeyError, match="Component 'Missing' not found"):
        get("Missing")

def test_auto_discovery(tmp_path):
    """
    Test import_all_modules by creating a temporary python package 
    with a registered class.
    """
    # Create a fake package structure: pkg/subpkg/module.py
    pkg_dir = tmp_path / "pkg"
    subpkg_dir = pkg_dir / "subpkg"
    subpkg_dir.mkdir(parents=True)
    
    (pkg_dir / "__init__.py").touch()
    (subpkg_dir / "__init__.py").touch()
    
    # Create a python file that registers a component
    code = """
from src.core.registry import register

@register
class AutoDiscoveredClass:
    pass
"""
    (subpkg_dir / "module.py").write_text(code)

    # Add tmp_path to sys.path so we can import 'pkg'
    sys.path.insert(0, str(tmp_path))
    
    try:
        # Run auto-discovery
        import_all_modules("pkg")
        
        # Verify it was registered
        cls = get("AutoDiscoveredClass")
        assert cls.__name__ == "AutoDiscoveredClass"
    finally:
        # Cleanup sys.path
        if str(tmp_path) in sys.path:
            sys.path.remove(str(tmp_path))
