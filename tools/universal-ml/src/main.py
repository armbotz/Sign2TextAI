import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from utils.config import load_config
from utils.logging import setup_logging, get_logger
from core.engine import Engine

# Providers
from data.dummy import DummyDataProvider
from data.asl import ASLDataProvider

# Adapters & Models
from models.dummy import DummyModelAdapter
from models.pytorch import PyTorchAdapter
from models.architectures.tcn import TCNModel
from models.architectures.lstm import LSTMModel
from models.architectures.transformer import TransformerModel
from models.architectures.conformer import ConformerModel
from models.architectures.gru import GRUModel

logger = get_logger(__name__)

def get_data_provider(config):
    """Factory for Data Providers"""
    # TODO: Use a proper registry
    if config.get('data', {}).get('type') == 'asl':
        return ASLDataProvider(config)
    return DummyDataProvider(config)

def get_model_adapter(config, device="cuda"):
    """Factory for Model Adapters"""
    model_type = config.get('model', {}).get('type', 'dummy')
    
    if model_type == 'dummy':
        return DummyModelAdapter(config, device)
    
    elif model_type == 'tcn':
        # Instantiate TCN
        model = TCNModel(
            num_classes=len(" abcdefghijklmnopqrstuvwxyz0123456789.,!?'") + 1,
            input_dim=config.get('model', {}).get('input_dim', 1629),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256),
            num_layers=config.get('model', {}).get('num_layers', 4),
            dropout=config.get('model', {}).get('dropout', 0.1)
        )
        return PyTorchAdapter(config, model, device)
        
    elif model_type == 'lstm':
        # Instantiate LSTM
        model = LSTMModel(
            num_classes=len(" abcdefghijklmnopqrstuvwxyz0123456789.,!?'") + 1,
            input_dim=config.get('model', {}).get('input_dim', 1629),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256),
            num_layers=config.get('model', {}).get('num_layers', 3),
            dropout=config.get('model', {}).get('dropout', 0.1)
        )
        return PyTorchAdapter(config, model, device)

    elif model_type == 'gru':
        model = GRUModel(
            num_classes=len(" abcdefghijklmnopqrstuvwxyz0123456789.,!?'") + 1,
            input_dim=config.get('model', {}).get('input_dim', 1629),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256),
            num_layers=config.get('model', {}).get('num_layers', 3),
            dropout=config.get('model', {}).get('dropout', 0.1)
        )
        return PyTorchAdapter(config, model, device)

    elif model_type == 'transformer':
        model = TransformerModel(
            num_classes=len(" abcdefghijklmnopqrstuvwxyz0123456789.,!?'") + 1,
            input_dim=config.get('model', {}).get('input_dim', 1629),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256),
            num_layers=config.get('model', {}).get('num_layers', 4),
            nhead=config.get('model', {}).get('nhead', 4),
            dropout=config.get('model', {}).get('dropout', 0.1)
        )
        return PyTorchAdapter(config, model, device)

    elif model_type == 'conformer':
        model = ConformerModel(
            num_classes=len(" abcdefghijklmnopqrstuvwxyz0123456789.,!?'") + 1,
            input_dim=config.get('model', {}).get('input_dim', 1629),
            hidden_dim=config.get('model', {}).get('hidden_dim', 256),
            num_layers=config.get('model', {}).get('num_layers', 4),
            nhead=config.get('model', {}).get('nhead', 4),
            dropout=config.get('model', {}).get('dropout', 0.1)
        )
        return PyTorchAdapter(config, model, device)
        
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def get_device(config):
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"

def main():
    parser = argparse.ArgumentParser(description="Universal ML Framework Entry Point")
    parser.add_argument("--config", type=str, default="config/debug.yaml", help="Path to config file")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode (sanity check)")
    parser.add_argument("overrides", nargs="*", help="Config overrides (e.g. training.epochs=5)")
    
    args = parser.parse_args()
    
    # 1. Load Config
    try:
        config = load_config(args.config, args.overrides)
    except FileNotFoundError:
        logger.warning(f"Config {args.config} not found. Using default dummy config.")
        config = {
            'trainer': {'epochs': 5, 'debug': args.debug},
            'data': {'size': 1000, 'batch_size': 32},
            'model': {}
        }
    
    # Force debug in config if CLI arg is present
    if args.debug:
        config.setdefault('trainer', {})['debug'] = True

    # 2. Setup Logging
    setup_logging(log_dir="reports/logs")
    logger.info("Initializing Universal ML Framework...")
    
    # 3. Initialize Components
    data_provider = get_data_provider(config)
    
    # Determine device
    device = get_device(config)
    logger.info(f"Using device: {device}")
    
    model_adapter = get_model_adapter(config, device)
    
    # 4. Run Engine
    engine = Engine(config, data_provider, model_adapter)
    engine.run()
    
    logger.info("Run completed successfully.")

if __name__ == "__main__":
    main()
