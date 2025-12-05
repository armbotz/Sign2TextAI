# app.py — FastAPI wrapper around your letter model
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn, os, io
import numpy as np
import pandas as pd
import cv2
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

from featureizer import Featureizer

CSV_PATH = os.environ.get("ASL_CSV", "hand_signals.csv")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- train once on startup (same as your script) ----
df = pd.read_csv(CSV_PATH)
df = df.loc[:, ~df.columns.str.contains(r"^Unnamed")]  # drop stray Excel columns
X = df.drop(columns=["letter"]).values
y = df["letter"].values

# keep your train/test split to mirror the script’s behavior
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

feat = Featureizer()

@app.get("/health")
def health():
    return {"ok": True, "num_features": X.shape[1], "num_classes": len(set(y))}

@app.post("/infer_letter")
async def infer_letter(file: UploadFile = File(...)):
    img_bytes = await file.read()
    arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"ok": False, "error": "bad image bytes"}

    vec = feat.from_bgr(frame)
    if vec is None:
        return {"ok": True, "letter": None, "conf": 0.0}

    # ensure feature length matches training columns
    if vec.size != X.shape[1]:
        return {
            "ok": False,
            "error": f"feature length {vec.size} != trained {X.shape[1]} "
                     f"(check feature order/length)."
        }

    proba = model.predict_proba([vec])[0]
    i = int(np.argmax(proba))
    letter = str(model.classes_[i])
    conf = float(proba[i])
    return {"ok": True, "letter": letter, "conf": conf}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8008"))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
