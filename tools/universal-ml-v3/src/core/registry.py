import importlib
import pkgutil
from typing import Any, Dict, Optional, Type

class Registry:
    """
    A simple registry to map string names to classes.
    Supports auto-discovery of modules.
    """

    def __init__(self, name: str):
        self._name = name
        self._module_map: Dict[str, Type] = {}

    def register(self, name: Optional[str] = None):
        """
        Decorator to register a class.
        @MODELS.register("MyModel")
        class MyModel...
        """
        def _register_decorator(cls: Type):
            key = name if name else cls.__name__
            if key in self._module_map:
                raise ValueError(f"Key '{key}' already registered in {self._name}")
            self._module_map[key] = cls
            return cls
        return _register_decorator

    def get(self, name: str) -> Type:
        """Retrieves a class by name."""
        if name not in self._module_map:
            raise KeyError(f"Key '{name}' not found in registry '{self._name}'. Available: {list(self._module_map.keys())}")
        return self._module_map[name]

    def create(self, name: str, **kwargs) -> Any:
        """Instantiates a class by name with kwargs."""
        cls = self.get(name)
        return cls(**kwargs)

    @staticmethod
    def find_modules(package_path: str):
        """
        Recursively imports modules in a package to trigger registration.
        Args:
            package_path: Dot-separated path (e.g., 'src.modeling.layers')
        """
        try:
            module = importlib.import_module(package_path)
        except ImportError:
            # If the package itself doesn't exist, just return
            return

        if hasattr(module, "__path__"):
            for _, name, _ in pkgutil.walk_packages(module.__path__, module.__name__ + "."):
                try:
                    importlib.import_module(name)
                except ImportError as e:
                    print(f"Warning: Could not import {name}: {e}")

# Global Registries
MODELS = Registry("MODELS")
DATASETS = Registry("DATASETS")
TASKS = Registry("TASKS")
OPTIMIZERS = Registry("OPTIMIZERS")
SCHEDULERS = Registry("SCHEDULERS")
LOSSES = Registry("LOSSES")
METRICS = Registry("METRICS")
