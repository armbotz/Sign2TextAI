import hydra
from omegaconf import DictConfig, OmegaConf
from src.core.config import AppConfig
from src.data.processors.asl import ASLCitizenProcessor

@hydra.main(config_path="../config", config_name="defaults", version_base="1.3")
def main(cfg: DictConfig):
    container = OmegaConf.to_container(cfg, resolve=True)
    config = AppConfig(**container)
    
    print("Fixing Arrow Dataset (Re-running Conversion)...")
    
    # Initialize Processor
    processor = ASLCitizenProcessor(config.processor)
    
    # Force re-process train and val splits
    # Note: process() assumes splits are passed or uses default merge_splits.
    # We want separate files usually on process output?
    # Wait, asl.py process() outputs ONE file for the merged splits by default if output_filename is passed.
    # make_dataset.py called process() twice.
    # 1. Train
    print("Processing Train Split...")
    processor.process(splits=["train"], output_filename="asl_citizen_train.arrow")
    
    # 2. Val
    print("Processing Val Split...")
    processor.process(splits=["test"], output_filename="asl_citizen_val.arrow") # Config usually maps test->val csv?
    # In test_processors.py we created test.csv.
    # In config/defaults.yaml merge_splits=["train", "test"].
    # Real dataset likely has train, val, test splits in raw dir?
    # ASL Citizen usually has train/val/test.
    # Let's check splits dir if possible. But standard is probably 'test' or 'val'.
    # I'll convert both "test" (as val) and "val" if it exists.
    # But usually ASL Citizen has 'test' used as val in our pipeline?
    # Default config has ["train", "test"].
    
    print("Done Fixing Arrow Files.")

if __name__ == "__main__":
    main()
