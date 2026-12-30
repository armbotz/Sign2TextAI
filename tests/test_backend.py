import sys
import os
import pytest
import numpy as np
from unittest.mock import MagicMock, patch

# Add backend to path
backend_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "apps", "backend"))
if backend_path not in sys.path:
    sys.path.append(backend_path)

# Mock modules that might not be installed or need GUI/Hardware
sys.modules['cv2'] = MagicMock()
sys.modules['mediapipe'] = MagicMock()
sys.modules['rtmlib'] = MagicMock()
sys.modules['google.generativeai'] = MagicMock()
sys.modules['gtts'] = MagicMock()
sys.modules['pygame'] = MagicMock()
sys.modules['torch'] = MagicMock()
sys.modules['torch.nn'] = MagicMock()
sys.modules['torch.amp'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['sklearn'] = MagicMock()
sys.modules['sklearn.model_selection'] = MagicMock()
sys.modules['sklearn.linear_model'] = MagicMock()

# Now imports
from webcam_pro_final import PersonTracker, FrameFeatureExtractor, SignSpotter
try:
    from featureizer import Featureizer
except ImportError:
    Featureizer = None

_skip_no_featureizer = pytest.mark.skipif(
    Featureizer is None, reason="Legacy featureizer module is not present in apps/backend"
)

def test_person_tracker_init():
    tracker = PersonTracker()
    assert tracker.have_prev is False
    assert np.array_equal(tracker.prev_center, np.array([0.5, 0.5], dtype=np.float32))

def test_person_tracker_reset():
    tracker = PersonTracker()
    tracker.have_prev = True
    tracker.prev_center[:] = 0.1
    tracker.reset()
    assert tracker.have_prev is False
    assert np.array_equal(tracker.prev_center, np.array([0.5, 0.5], dtype=np.float32))

def test_feature_extractor_init():
    fe = FrameFeatureExtractor()
    assert fe.have_prev is False

def test_sign_spotter_init():
    sp = SignSpotter()
    assert sp.state == "idle"
    assert len(sp._feat_buf) == 0

@_skip_no_featureizer
def test_featureizer_init():
    # Mock handDetector inside Featureizer
    with patch('hand_detector2.handDetector') as mock_hdm:
        f = Featureizer()
        assert f.detector is not None

@_skip_no_featureizer
def test_featureizer_from_bgr_no_hands():
    with patch('hand_detector2.handDetector') as mock_hdm:
        mock_instance = mock_hdm.return_value
        mock_instance.find_position.return_value = [] # No hands
        
        f = Featureizer()
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        res = f.from_bgr(img)
        assert res is None

@_skip_no_featureizer
def test_featureizer_from_bgr_with_hands():
    with patch('hand_detector2.handDetector') as mock_hdm:
        mock_instance = mock_hdm.return_value
        # Mocking 21 landmarks for one hand
        # Format: (classification_label, [[id, x, y], ...])
        landmarks = [
            ("Right", [[i, i*10, i*20] for i in range(21)])
        ]
        mock_instance.find_position.return_value = landmarks
        
        f = Featureizer()
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        res = f.from_bgr(img)
        
        assert res is not None
        assert res.size == 42 # 21 * 2 (x,y)
        # Check first landmark (id=0) x,y -> 0,0
        assert res[0] == 0
        assert res[1] == 0
        # Check second landmark (id=1) x,y -> 10,20
        assert res[2] == 10
        assert res[3] == 20
