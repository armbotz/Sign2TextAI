import logging
import sys
from pathlib import Path
from rich.logging import RichHandler
from rich.console import Console

# Global console for rich output
console = Console()

def setup_logging(log_dir: str = None, level: str = "INFO"):
    """
    Configures logging to both console (Rich) and file.
    """
    handlers = [
        RichHandler(console=console, rich_tracebacks=True, markup=True)
    ]
    
    if log_dir:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / "training.log")
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
        handlers.append(file_handler)

    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers
    )
    
    # Suppress noisy libraries
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)

def get_logger(name: str):
    return logging.getLogger(name)
