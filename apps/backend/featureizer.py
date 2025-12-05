# featureizer.py — build features exactly like letter_interpreter.py
import numpy as np
import cv2
import hand_detector2 as hdm  # your module

class Featureizer:
    """
    Uses your MediaPipe wrapper (hand_detector2.handDetector) to extract landmarks,
    then flattens pixel coords [x0,y0,x1,y1,...] for the FIRST detected hand.
    This matches the 'location_vector' your training uses.
    """

    def __init__(self):
        self.detector = hdm.handDetector()

    def from_bgr(self, img_bgr):
        """
        Returns a 1D numpy array of length 42 (21 landmarks * 2: x,y) or None if no hand.
        """
        # run your detector exactly like your script
        img = self.detector.find_hands(img_bgr, draw=False)
        landmarks = self.detector.find_position(img, draw=False)

        if not landmarks:  # no hands
            return None

        # Take FIRST hand (your letter script only uses one hand)
        lmlist = landmarks[0][1]  # list of [id, x, y]
        # EXACT flatten order used in letter_interpreter.py:
        # np.array([coord for lm in lmlist for coord in lm[1:3]])
        loc_vec = [coord for lm in lmlist for coord in lm[1:3]]
        vec = np.asarray(loc_vec, dtype=np.float32)

        # Safety: if landmarks were fewer than 21 for some reason, bail out
        if vec.size != 42:
            return None

        return vec
