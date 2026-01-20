import importlib
import pkgutil
import inspect
import os
import sys

class Registry:
    """
    Central component store. 
    Maps string names to class constructors.
    """
    _registry = {}

    @classmethod
    def register(cls, name_or_cls=None):
        """
        Decorator to register a class.
        Usage: 
            @register
            class MyClass: ...
            
            @register("CustomName")
            class MyClass: ...
        """
        def _register(component_cls):
            name = name_or_cls if isinstance(name_or_cls, str) else component_cls.__name__
            if name in cls._registry:
                 # Warn or Overwrite? For now, silent overwrite is dangerous, let's allow it but maybe warn in future.
                 pass
            cls._registry[name] = component_cls
            return component_cls

        if inspect.isclass(name_or_cls):
            # Called as @register without parens
            return _register(name_or_cls)
        else:
            # Called as @register("Name")
            return _register

    @classmethod
    def get(cls, name: str):
        if name not in cls._registry:
            raise KeyError(f"Component '{name}' not found in registry. Available: {list(cls._registry.keys())}")
        return cls._registry[name]

    @classmethod
    def build(cls, name: str, **kwargs):
        component_cls = cls.get(name)
        return component_cls(**kwargs)

# Public API aliases
register = Registry.register
get = Registry.get
build = Registry.build

def import_all_modules(root_package: str):
    """
    Recursively import all modules in a package to trigger @register decorators.
    
    Args:
        root_package (str): The package name to import (e.g., "src.modeling").
    """
    try:
        package = importlib.import_module(root_package)
    except ImportError as e:
        print(f"Warning: Could not import {root_package}: {e}")
        return

    # If it's a file, we are done
    if not hasattr(package, "__path__"):
        return

    # Walk through the package
    for _, name, is_pkg in pkgutil.walk_packages(package.__path__, prefix=package.__name__ + "."):
        try:
            importlib.import_module(name)
        except Exception as e:
            print(f"Warning: Failed to import {name}: {e}")
