from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any
import json
import logging
from rich.console import Console

console = Console()
logger = logging.getLogger(__name__)

class AbstractProcessor(ABC):
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def process(self, output_filename: str = "dataset.arrow") -> Path:
        """
        Main processing loop.
        Should return the path to the final arrow file.
        """
        pass

    def save_manifest(self, metadata: Dict[str, Any], filename: str = "manifest.json"):
        """
        Saves metadata manifest to output directory.
        """
        manifest_path = self.output_dir / filename
        with open(manifest_path, "w") as f:
            json.dump(metadata, f, indent=2)
        console.print(f"[green]Saved manifest to {manifest_path}[/green]")
