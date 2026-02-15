# Module: Visual Plotter
# Handles drawing of skeletal keypoints on images/canvases. Supports confidence thresholding, color coding, and coordinate denormalization.


def __init__(config: Dict = None):
    """
    Config: `connections` (skeleton), `colors` (left/right hand), `confidence_threshold` (float), `resolution` (h, w).
    Returns: None
    """
    # TODO: Implement __init__
    pass


def draw_pose(keypoints: Tensor, canvas: np.ndarray = None):
    """
    1. If canvas is None, create black canvas using resolution.
    2. Denormalize keypoints (-1..1 -> 0..W).
    3. Draw lines and dots. If keypoint[3] (visibility) < threshold, skip it.
    Returns: np.ndarray
    """
    # TODO: Implement draw_pose
    pass


def _denormalize(coords: Tensor, shape: Tuple):
    """
    Map normalized coordinates to pixel values based on canvas shape.
    Returns: Tensor
    """
    # TODO: Implement _denormalize
    pass
