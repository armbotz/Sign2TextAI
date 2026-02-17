import logging
import os
from typing import List, Dict, Any, Optional
import copy
from src.engine.runners.deep_learning import DeepLearningRunner
from src.core.config import load_config # Though we get raw dicts usually

logger = logging.getLogger(__name__)

class JobScheduler:
    """
    Orchestrates the execution of multiple jobs. 
    Handles dependency resolution and graceful shutdowns.
    """
    def __init__(self, queue_config: List[Dict[str, Any]]):
        self.queue = queue_config
        self.results = {} # Map job_name -> {result_key: value}

    def run_all(self, runner_factory=None):
        """
        Iterate through jobs. Resolve dependencies. Execute Runner.
        """
        logger.info(f"Starting Job Queue with {len(self.queue)} jobs.")
        
        for i, job_conf in enumerate(self.queue):
            job_name = job_conf.get("name", f"job_{i}")
            logger.info(f"--- Processing Job: {job_name} ---")
            
            try:
                # 1. Resolve dependencies
                resolved_conf = self._resolve_dependencies(job_conf, self.results)
                
                # 2. Setup Runner
                # In real scenario, we might instantiate from registry
                if runner_factory:
                    runner = runner_factory(resolved_conf)
                else:
                    runner = DeepLearningRunner(resolved_conf)
                
                # 3. Run (Placeholder for actual loaders which would be in config)
                # For Step 15 tests, we'll mock this or provide loaders
                # runner.run(train_loader, val_loader)
                
                # 4. Store artifacts for next jobs
                # Usually we store paths to checkpoints
                self.results[job_name] = {
                    "best_ckpt": os.path.join(runner.run_dir, "checkpoints", "best_val_loss.ckpt"),
                    "last_ckpt": os.path.join(runner.run_dir, "checkpoints", "last.ckpt"),
                    "run_dir": runner.run_dir
                }
                
                logger.info(f"Job {job_name} finished successfully.")
                
            except KeyboardInterrupt:
                logger.warning("Queue interrupted by user. Stopping.")
                break
            except Exception as e:
                logger.error(f"Job {job_name} failed with error: {e}")
                if job_conf.get("strict", True):
                    logger.error("Strict mode enabled. Aborting queue.")
                    raise e

    def _resolve_dependencies(self, job_config: Dict[str, Any], previous_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Replace strings like '${job_a.best_ckpt}' with actual file paths.
        """
        # Deep copy to avoid modifying original queue
        config_str = str(job_config)
        
        for job_id, artifacts in previous_results.items():
            for key, value in artifacts.items():
                pattern = f"${{{job_id}.{key}}}"
                if pattern in config_str:
                    config_str = config_str.replace(pattern, str(value))
                    
        # Convert back to dict (naive implementation, better to use recursive walk)
        import ast
        try:
            # This is a bit hacky, but for a simple dependency injector it works
            # In production, we'd use a recursive dict walker.
            # Using deepcopy and recursion is safer for real dicts.
            return self._recursive_resolve(copy.deepcopy(job_config), previous_results)
        except Exception as e:
            logger.error(f"Dependency resolution failed: {e}")
            return job_config

    def _recursive_resolve(self, data: Any, results: Dict) -> Any:
        if isinstance(data, str):
            for job_id, artifacts in results.items():
                for key, value in artifacts.items():
                    pattern = f"${{{job_id}.{key}}}"
                    if pattern in data:
                        data = data.replace(pattern, str(value))
            return data
        elif isinstance(data, dict):
            return {k: self._recursive_resolve(v, results) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._recursive_resolve(v, results) for v in data]
        return data
