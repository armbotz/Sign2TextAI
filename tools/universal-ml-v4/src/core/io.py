
import os
import pathlib

def ensure_dir(path: str):
    """
    Ensure the directory exists. Create if missing (recursive).
    """
    pathlib.Path(path).mkdir(parents=True, exist_ok=True)
