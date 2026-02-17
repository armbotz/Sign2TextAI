import pytest
import os
from src.execution.queue import JobScheduler

class MockRunner:
    def __init__(self, config):
        self.config = config
        self.run_dir = config.get("run_dir", "dummy")
    def run(self, *args, **kwargs):
        pass

def test_sequential_execution():
    """
    Queue 2 dummy jobs.
    """
    queue = [
        {"name": "job1", "run_dir": "dir1"},
        {"name": "job2", "run_dir": "dir2"}
    ]
    scheduler = JobScheduler(queue)
    
    executed_jobs = []
    def runner_factory(conf):
        executed_jobs.append(conf["name"])
        return MockRunner(conf)
        
    scheduler.run_all(runner_factory=runner_factory)
    
    assert executed_jobs == ["job1", "job2"]
    assert "job1" in scheduler.results
    assert "job2" in scheduler.results

def test_dependency_resolution():
    """
    Job 2 depends on Job 1's output.
    """
    queue = [
        {"name": "job1", "run_dir": "results/j1"},
        {"name": "job2", "load_weights": "${job1.best_ckpt}"}
    ]
    scheduler = JobScheduler(queue)
    
    configs = []
    def runner_factory(conf):
        configs.append(conf)
        return MockRunner(conf)
        
    scheduler.run_all(runner_factory=runner_factory)
    
    # Check if job2 config was resolved
    job2_conf = configs[1]
    expected_path = os.path.join("results/j1", "checkpoints", "best_val_loss.ckpt")
    # Note: os.path.join on Windows uses backslashes
    assert job2_conf["load_weights"] == expected_path

def test_keyboard_interrupt_handling():
    """
    Simulate Ctrl+C.
    """
    queue = [{"name": "j1"}, {"name": "j2"}]
    scheduler = JobScheduler(queue)
    
    def runner_factory(conf):
        if conf["name"] == "j1":
            raise KeyboardInterrupt()
        return MockRunner(conf)
        
    scheduler.run_all(runner_factory=runner_factory)
    
    # j2 should not be in results
    assert "j1" not in scheduler.results
    assert "j2" not in scheduler.results
