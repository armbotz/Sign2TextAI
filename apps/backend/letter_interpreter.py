import hand_detector2 as hdm
import cv2
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import time
from gtts import gTTS
import io
import pygame
import warnings
import sys


warnings.filterwarnings("ignore")

# --- Model prep ---
data = pd.read_csv('hand_signals.csv')
data = data.loc[:, ~data.columns.str.contains('^Unnamed')]
X = data.drop('letter', axis=1)
y = data['letter']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

def speech(text: str) -> None:
    myobj = gTTS(text=text, lang='en', slow=False)
    mp3_fp = io.BytesIO()
    myobj.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    pygame.mixer.music.load(mp3_fp, 'mp3')
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)

def main() -> None:
    pygame.mixer.init()
    cap = cv2.VideoCapture(0)
    detector = hdm.handDetector()


    # --- runtime state ---
    letters = [0]
    word = ''
    words = []
    lmlist = None
    end = time.time()
    IDLE_THRESHOLD = 3.0
    confidence_threshold = 0.7
    capturing = False

    while True:
        success, img = cap.read()
        if not success:
            break
        img = cv2.flip(img, 1)
        key = cv2.waitKey(1) & 0xFF

        img = detector.find_hands(img, draw=False)
        landmarks = detector.find_position(img)

        # --- No hand detected: start/continue idle timing ---
        if not landmarks:
            now = time.time()
            idle_time = now - end
            if idle_time >= IDLE_THRESHOLD and capturing and word != '':
                speech(word)
                words.append(word)
                print()
                word = ''
                letters = [0]
                capturing = False
            # show the current camera frame
            cv2.imshow("Image", img)

            # quit?
            if key == ord('q'):
                break
            continue

        # --- One hand detected ---
        if len(landmarks) == 1:
            end = time.time()
            lmlist = landmarks[0][1]

            p1 = (min(pt[1] for pt in lmlist) - 25, min(pt[2] for pt in lmlist) - 25)
            p2 = (max(pt[1] for pt in lmlist) + 25, max(pt[2] for pt in lmlist) + 25)
            cv2.rectangle(img, p1, p2, (255, 255, 255), 3)


            location_vector = np.array([coord for lm in lmlist for coord in lm[1:3]]).reshape(1, -1)


            probabilities = model.predict_proba(location_vector)
            if np.max(probabilities) > confidence_threshold:
                predicted_letter = model.predict(location_vector)[0]
                if predicted_letter == letters[-1]:
                    letters.append(predicted_letter)
                else:
                    letters = [predicted_letter]
                cv2.putText(img, predicted_letter, (p1[0], p1[1] - 10),
                            cv2.QT_FONT_NORMAL, 3, (255, 255, 255), 3)

            if len(letters) == 20:
                word += letters[0]
                letters = [0]
                capturing = True
                print('\r' + word, end='', flush=True)

        cv2.imshow("Image", img)

        if key == ord('c') and lmlist:
            pass

        if key == ord('q'):
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
