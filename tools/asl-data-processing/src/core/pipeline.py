import logging
from typing import List, Dict, Any
from .processor import BaseProcessor
import importlib

logger = logging.getLogger(__name__)

class Pipeline:
    def __init__(self, config: List[Dict[str, Any]]):
        self.steps: List[BaseProcessor] = []
        self._build_pipeline(config)

    def _build_pipeline(self, config: List[Dict[str, Any]]):
        for step_config in config:
            name = step_config['name']
            params = step_config.get('params', {})
            
            try:
                # Dynamic import based on name
                # Assumes processors are in src.processors.<name>
                # and class name is <Name>Processor or specific mapping
                
                # Mapping common names to modules/classes
                module_name = f"src.processors.{name}"
                if name == "feature_selection":
                    module_name = "src.processors.selection"
                
                module = importlib.import_module(module_name)
                
                # Find the class that inherits from BaseProcessor
                processor_class = None
                for attr_name in dir(module):
                    attr = getattr(module, attr_name)
                    if isinstance(attr, type) and issubclass(attr, BaseProcessor) and attr is not BaseProcessor:
                        processor_class = attr
                        break
                
                if processor_class:
                    logger.info(f"Initializing processor: {name}")
                    self.steps.append(processor_class(params))
                else:
                    logger.error(f"No BaseProcessor found in {module_name}")
                    
            except ImportError as e:
                logger.error(f"Could not import processor {name}: {e}")
            except Exception as e:
                logger.error(f"Error initializing processor {name}: {e}")

    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        for step in self.steps:
            try:
                data = step.process(data)
                if data is None:
                    return None
            except Exception as e:
                logger.error(f"Error in step {step}: {e}")
                return None
        return data
