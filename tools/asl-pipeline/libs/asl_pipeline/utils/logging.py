"""Logging helpers for asl_pipeline."""
import logging
from typing import Optional


def get_logger(name: str, verbosity: Optional[str] = None) -> logging.Logger:
    """Return a configured logger.

    verbosity: quiet|info|debug
    """
    lvl_map = {"quiet": logging.WARNING, "info": logging.INFO, "debug": logging.DEBUG}
    logger = logging.getLogger(name)
    if verbosity is None:
        lvl = logging.INFO
    else:
        lvl = lvl_map.get(verbosity, logging.INFO)
    logger.setLevel(lvl)

    # if no handlers, add a simple stream handler
    if not logger.handlers:
        sh = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger
