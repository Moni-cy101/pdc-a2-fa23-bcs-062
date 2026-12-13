"""Food-101 classifier web app (FA23-BCS-062).

GET  /accuracy -> values of metrics.json that describe the served model
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms as T

HERE = Path(os.environ.get("MODEL_DIR", Path(__file__).parent))
torch.set_num_threads(max(1, os.cpu_count() or 1))

# ---- load model + metrics once at start-up
ckpt = torch.load(HERE / "model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

METRICS = json.load(open(HERE / "metrics.json"))
FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]

# exactly the same test-time preprocessing as kaggle/train.py
TF = T.Compose([
    T.Resize(256), T.CenterCrop(224), T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food-101 classifier - FA23-BCS-062")


@app.get("/")
def root():
    return {"service": "food101", "student_id": METRICS["student_id"],
            "endpoints": ["/accuracy", "/predict"]}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in FIELDS}


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    data = await image.read()
    try:
        im = Image.open(io.BytesIO(data))
        im.draft("RGB", (320, 320))   # same fast decode as in training
        im = im.convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="could not read image")
    with torch.inference_mode():
        probs = torch.softmax(model(TF(im).unsqueeze(0)), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[idx.item()], "confidence": round(conf.item(), 4)}
