from .baseline import ASLModel
from .tcn import TCNModel

def create_model(config, num_classes):
    model_type = config.get('model', {}).get('type', 'baseline')
    
    if model_type == 'baseline':
        return ASLModel(
            num_classes=num_classes,
            input_dim=config['model'].get('input_dim', 1629),
            hidden_dim=config['model'].get('hidden_dim', 256),
            num_layers=config['model'].get('num_layers', 3),
            dropout=config['model'].get('dropout', 0.1)
        )
    elif model_type == 'tcn':
        return TCNModel(
            num_classes=num_classes,
            input_dim=config['model'].get('input_dim', 1629),
            hidden_dim=config['model'].get('hidden_dim', 256),
            num_layers=config['model'].get('num_layers', 4),
            kernel_size=config['model'].get('kernel_size', 3),
            dropout=config['model'].get('dropout', 0.1)
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
