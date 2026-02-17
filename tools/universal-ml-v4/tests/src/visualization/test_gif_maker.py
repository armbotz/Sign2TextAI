import pytest
import numpy as np
import os
import tempfile
from src.visualization.gif_maker import GIFMaker

def test_save_gif_with_text():
    """
    Pass frames and text 'Hello'.
    Expect: GIF created.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "test.gif")
        maker = GIFMaker()
        
        # Create 3 dummy frames (BGR)
        frames = [np.zeros((100, 100, 3), dtype=np.uint8) for _ in range(3)]
        
        maker.create_gif(frames, output_path, fps=5, text="Hello")
        
        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0
