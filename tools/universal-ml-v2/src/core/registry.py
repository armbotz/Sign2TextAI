from typing import Type, Dict, Any

class Registry:
    """
    Central registry for decoupling string names from class constructors.
    """
    _REGISTRY: Dict[str, Type[Any]] = {}

    @classmethod
    def register(cls, name: str):
        def decorator(obj):
            if name in cls._REGISTRY:
                pass # Check logic? Or just overwrite.
                # print(f"Warning: Overwriting {name} in registry")
            cls._REGISTRY[name] = obj
            return obj
        return decorator

    @classmethod
    def get(cls, name: str) -> Type[Any]:
        if name not in cls._REGISTRY:
            raise KeyError(f"'{name}' not found in Registry. Available: {list(cls._REGISTRY.keys())}")
        return cls._REGISTRY[name]

# Public Decorator
register = Registry.register
