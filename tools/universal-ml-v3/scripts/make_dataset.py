
import sys
import logging
from pathlib import Path
from rich.console import Console
from rich.logging import RichHandler

# Ensure src is in path
sys.path.append(str(Path(__file__).parent.parent))

from src.core.config import AppConfig
from src.data.processors.asl import ASLCitizenProcessor
from src.data.scan import ScanJob

def main():
    # Setup Fancy Logging
    logging.basicConfig(
        level="INFO",
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True)]
    )
    console = Console()
    
    # 1. Load Config
    config_path = "config/defaults.yaml"
    console.rule("[bold blue]Step 1: Loading Config[/]")
    try:
        config = AppConfig.load(config_path)
        console.print(f"Loaded config from [green]{config_path}[/]")
    except Exception as e:
        console.print(f"[bold red]Failed to load config:[/]\n{e}")
        return

    # 2. Run Data Processor
    console.rule("[bold blue]Step 2: Keypoint Extraction & Conversion[/]")
    try:
        processor = ASLCitizenProcessor(config.processor)
        
        # Stage 1: Extraction
        if not config.processor.rerun_extraction:
            console.print("Checking for existing keypoints (Lazy Mode)...")
        processor.extract_keypoints()
        
        # Stage 2: Conversion
        arrow_path = processor.process()
        console.print(f"[bold green]Data processed successfully:[/] {arrow_path}")
        
    except Exception as e:
        console.print(f"[bold red]Processing Failed:[/]")
        console.print_exception()
        return

    # 3. Run ScanJob (Scalar Fitting)
    console.rule("[bold blue]Step 3: Scalar Fitting & Verification[/]")
    try:
        stats_path = Path(config.data.stats_path) if config.data.stats_path else Path("stats.json")
        job = ScanJob(Path(arrow_path), stats_path)
        
        # Pass the model name from config
        job.run(pretrained_model_name=config.data.pretrained_tokenizer_model)
        
        console.print("[bold green]ScanJob Completed![/]")
        
    except Exception as e:
        console.print(f"[bold red]ScanJob Failed:[/]")
        console.print_exception()
        return

if __name__ == "__main__":
    main()
