"""Small timing utilities."""
import time
from functools import wraps
from typing import Callable


def timeit(func: Callable):
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.time()
        res = func(*args, **kwargs)
        t1 = time.time()
        print(f"{func.__name__} took {t1-t0:.3f}s")
        return res

    return wrapper
