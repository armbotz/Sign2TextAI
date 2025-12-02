import glob
from pathlib import Path
from typing import List, Set
try:
    from .config import Config
except ImportError:
    from config import Config
import logging

logger = logging.getLogger(__name__)

class ManifestSystem:
    def __init__(self, config: Config):
        self.config = config
        self.input_pattern = config.videos_glob_pattern
        self.output_dir = config.keypoints_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Lock directory for active processing
        self.lock_dir = config.output_dir / ".locks"
        self.lock_dir.mkdir(parents=True, exist_ok=True)

    def scan(self) -> List[Path]:
        """
        Scans input and output directories to determine which videos need processing.
        Returns a list of Path objects for input videos.
        """
        logger.info(f"Scanning inputs: {self.input_pattern}")
        input_files = sorted([Path(p) for p in glob.glob(self.input_pattern)])
        
        if not input_files:
            logger.warning("No input videos found!")
            return []

        # Scan existing outputs
        existing_outputs = {
            p.stem for p in self.output_dir.glob("*.parquet")
        }
        
        # Scan active locks (crashed or running)
        # Ideally we might want to clear locks on startup if we assume single instance
        # For now, we ignore locks during scan-to-do, but we could use them to skip active ones if running multiple instances.
        # Here we assume one main process run.
        
        todo = []
        for vid_path in input_files:
            vid_name = vid_path.stem
            if vid_name in existing_outputs:
                continue
            todo.append(vid_path)
            
        logger.info(f"Found {len(input_files)} videos. {len(existing_outputs)} already done. {len(todo)} to do.")
        return todo

    def lock(self, video_name: str) -> bool:
        """Creates a lock file. Returns True if successful, False if already locked."""
        lock_file = self.lock_dir / f"{video_name}.lock"
        try:
            # Exclusive creation
            with open(lock_file, 'x') as f:
                f.write("locked")
            return True
        except FileExistsError:
            return False

    def unlock(self, video_name: str):
        """Removes the lock file."""
        lock_file = self.lock_dir / f"{video_name}.lock"
        try:
            lock_file.unlink()
        except FileNotFoundError:
            pass
            
    def clear_locks(self):
        """Clears all locks. Call this on startup if you are sure no other workers are running."""
        for p in self.lock_dir.glob("*.lock"):
            p.unlink()
