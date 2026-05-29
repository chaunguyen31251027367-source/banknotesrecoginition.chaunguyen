import os
import io
import base64
import numpy as np
from flask import Flask, request, render_template, jsonify
from PIL import Image

import keras
original_init = keras.layers.Layer.__init__
def patched_init(self, *args, **kwargs):
    kwargs.pop('quantization_config', None)
    original_init(self, *args, **kwargs)
keras.layers.Layer.__init__ = patched_init

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app = Flask(__name__)

MODEL_PATH = os.environ.get("MODEL_PATH", "banknote_model_best.h5")
model = load_model(MODEL_PATH)

CLASS_LABELS = {
    0: "100",
    1: "200",
    2: "500",
    3: "2000",
    4: "5000",
    5: "10000",
    6: "20000",
    7: "50000",
    8: "100000",
    9: "200000",
    10: "500000",
}

DISPLAY_LABELS = {
    "100":    "100 đồng",
    "200":    "200 đồng",
    "500":    "500 đồng",
    "2000":   "2.000 đồng",
    "5000":   "5.000 đồng",
    "10000":  "10.000 đồng",
    "20000":  "20.000 đồng",
    "50000":  "50.000 đồng",
    "100000": "100.000 đồng",
    "200000": "200.000 đồng",
    "500000": "500.000 đồng",
}

IMG_SIZE = (224, 224)

def preprocess(pil_img):
    pil_img = pil_img.convert("RGB").resize(IMG_SIZE)
    arr = img_to_array(pil_img) / 255.0
    return np.expand_dims(arr, axis=0)

def predict(pil_img):
    arr = preprocess(pil_img)
    preds = model.predict(arr)
    idx = int(np.argmax(preds[0]))
    confidence = float(np.max(preds[0])) * 100
    label_key = CLASS_LABELS.get(idx, "Không rõ")
    display = DISPLAY_LABELS.get(label_key, label_key)
    return display, round(confidence, 1)

def img_to_b64(pil_img):
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict_route():
    pil_img = None

    # Camera base64 path
    image_data = request.form.get("image_data", "")
    if image_data and image_data.startswith("data:image"):
        header, encoded = image_data.split(",", 1)
        pil_img = Image.open(io.BytesIO(base64.b64decode(encoded)))

    # File upload path
    elif "file" in request.files:
        f = request.files["file"]
        if f and f.filename:
            pil_img = Image.open(f.stream)

    if pil_img is None:
        return render_template("index.html", error="Vui lòng chọn ảnh hoặc chụp camera!")

    result, confidence = predict(pil_img)
    image_b64 = img_to_b64(pil_img)
    return render_template("result.html", result=result, confidence=confidence, image_b64=image_b64)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
