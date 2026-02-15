import glob
import os
from typing import Dict, Any, Iterator, List, Optional
from src.core.block import Block
from src.core.registry import register

@register("blocks", "FileSourceBlock")
class FileSourceBlock(Block):
    """
    A concrete Data Cell that iterates over files matching a pattern. 
    Ensures deterministic order.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.path = config.get("path")
        self.glob_pattern = config.get("glob_pattern", "*")
        if not self.path:
            raise ValueError("FileSourceBlock requires 'path' in config")

    def process(self, data: Any = None) -> Iterator[Dict[str, Any]]:
        """
        Yields a dictionary {'path': str, 'metadata': dict} for each file found.
        """
        files = self._scan_directory(self.path, self.glob_pattern)
        for f in files:
            yield {"path": f, "metadata": {}}

    def _scan_directory(self, path: str, pattern: str) -> List[str]:
        """
        Helper to perform the glob scan. MUST sort the results to ensure determinism.
        """
        full_pattern = os.path.join(path, pattern)
        files = glob.glob(full_pattern, recursive=True)
        # Filter out directories
        files = [f for f in files if os.path.isfile(f)]
        return sorted(files)

@register("blocks", "LegacyV3SourceBlock")
class LegacyV3SourceBlock(Block):
    """
    Adapts existing V3 Arrow files to the V4 Block interface.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        # TODO: Implement LegacyV3SourceBlock init

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields samples from V3 Arrow file.
        """
        # TODO: Implement LegacyV3SourceBlock process
        yield {}

    def __len__(self) -> int:
        # TODO: Implement LegacyV3SourceBlock len
        return 0

@register("blocks", "ArrowSourceBlock")
class ArrowSourceBlock(Block):
    """
    Reads from an Apache Arrow file (Memory Mapped).
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        # TODO: Implement ArrowSourceBlock init

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields rows from the Arrow table.
        """
        # TODO: Implement ArrowSourceBlock process
        yield {}

    def __len__(self) -> int:
        # TODO: Implement ArrowSourceBlock len
        return 0
