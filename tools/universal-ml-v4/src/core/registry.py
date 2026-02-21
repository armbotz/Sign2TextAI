
from typing import Type, Dict, Any, List

class RegistryError(Exception):
    pass

class Registry:
    _registries: Dict[str, Dict[str, Type]] = {}

    @classmethod
    def register(cls, registry_name: str, name: str, obj: Type, exist_ok: bool = False):
        if registry_name not in cls._registries:
            cls._registries[registry_name] = {}
        
        if name in cls._registries[registry_name] and not exist_ok:
            raise RegistryError(f"'{name}' is already registered in '{registry_name}'")
        
        cls._registries[registry_name][name] = obj

    @classmethod
    def get(cls, registry_name: str, key: str) -> Type:
        if registry_name not in cls._registries:
            raise KeyError(f"Registry '{registry_name}' not found")
        
        if key not in cls._registries[registry_name]:
            raise KeyError(f"Key '{key}' not found in registry '{registry_name}'")
        
        return cls._registries[registry_name][key]

    @classmethod
    def list_keys(cls, registry_name: str) -> List[str]:
        if registry_name not in cls._registries:
            return []
        return list(cls._registries[registry_name].keys())

# --- Public API ---

def register(registry_name: str, name: str = None, obj: Type = None, exist_ok: bool = False):
    """
    Decorator or function to register a class.
    Usage:
    @register("models", "MyModel")
    class MyModel: ...
    
    or
    register("models", "MyModel", MyModel)
    """
    def _register(cls_or_func):
        key = name if name else cls_or_func.__name__
        Registry.register(registry_name, key, cls_or_func, exist_ok)
        return cls_or_func

    if obj is None:
        # Used as decorator: @register(...)
        return _register
    else:
        # Used as function: register(..., obj=MyClass)
        return _register(obj)

def get(registry_name: str, key: str) -> Type:
    return Registry.get(registry_name, key)

def list_keys(registry_name: str) -> List[str]:
    return Registry.list_keys(registry_name)

def auto_discover(src_root: str, pattern: str = "src"):
    """
    Recursively find python modules in src_root and import them to trigger registration.
    """
    import importlib
    import pkgutil
    import sys
    import os
    
    # Ensure CWD is in path so 'src.xxx' imports work
    cwd = os.getcwd()
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    for root, dirs, files in os.walk(src_root):
        for file in files:
            if file.endswith(".py") and not file.startswith("__"):
                # Construct module path relative to CWD so it matches normal imports
                # e.g. "src/data/adapters/runtime.py" -> "src.data.adapters.runtime"
                rel_path = os.path.relpath(os.path.join(root, file), cwd)
                module_name = rel_path.replace(os.sep, ".")[:-3]  # remove .py

                # Skip modules already imported to avoid duplicate registration
                if module_name in sys.modules:
                    continue

                try:
                    importlib.import_module(module_name)
                except ImportError:
                    pass
                except Exception:
                    pass
