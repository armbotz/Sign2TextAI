from itertools import product

# Parameter Grid
PARAM_GRID = {
    'model_complexity': [0, 1],
    'refine_face_landmarks': [True, False],
    'min_detection_confidence': [0.3, 0.5],
    'min_tracking_confidence': [0.5]
}

def get_configs():
    """Generates all combinations of parameters."""
    keys = PARAM_GRID.keys()
    values = PARAM_GRID.values()
    for instance in product(*values):
        yield dict(zip(keys, instance))
