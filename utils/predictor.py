"""Loads the trained CNN and turns an uploaded image into text."""
import json
from pathlib import Path

import cv2
import numpy as np

from preprocessing.image import binarize, segment, to_model_input

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MAX_BYTES = 5 * 1024 * 1024


def load_model():
    from tensorflow import keras
    model = keras.models.load_model(MODEL_DIR / "cnn.keras")
    labels = json.loads((MODEL_DIR / "labels.json").read_text(encoding="utf-8"))
    return model, labels


def read_image(data):
    """Validate the uploaded bytes and decode them. Raises ValueError with a clear message."""
    if len(data) > MAX_BYTES:
        raise ValueError("The file is larger than 5 MB. Upload a smaller image.")
    if not (data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8\xff")):
        raise ValueError("This is not a real PNG or JPEG image.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("The image is damaged and cannot be opened.")
    if img.dtype != np.uint8:
        img = (img / 256).astype(np.uint8)
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:  # put transparent images on white
        alpha = img[:, :, 3:] / 255
        return (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return img


def recognize(bgr, model, labels, threshold=0.5):
    """Return (text, details, boxed_image). Unsure characters are written as '?'."""
    mask = binarize(bgr)
    lines = segment(mask)
    total = sum(len(line) for line in lines)
    if total == 0:
        raise ValueError("No handwriting found. Use dark ink on plain paper.")
    if total > 300:
        raise ValueError("Too many marks found. Crop the image or use plain, unlined paper.")
    crops = [to_model_input(mask[y:y + h, x:x + w]) for line in lines for x, y, w, h in line]
    batch = np.array(crops, np.float32)[..., None] / 255.0  # normalise to 0..1
    probs = model.predict(batch, verbose=0)

    scale = mask.shape[1] / bgr.shape[1]
    boxed = cv2.resize(bgr, None, fx=scale, fy=scale)
    text_lines, details, i = [], [], 0
    for line in lines:
        typical_w = np.median([b[2] for b in line])
        text, prev_end = "", None
        for x, y, w, h in line:
            best = int(np.argmax(probs[i]))
            conf = float(probs[i][best])
            char = labels[best] if conf >= threshold else "?"
            if prev_end is not None and x - prev_end > typical_w * 0.9:
                text += " "
            text += char
            prev_end = x + w
            details.append({"Character": char, "Best guess": labels[best],
                            "Confidence (%)": round(conf * 100, 1)})
            cv2.rectangle(boxed, (x, y), (x + w, y + h), (220, 130, 30), 2)
            i += 1
        text_lines.append(text)
    return "\n".join(text_lines), details, cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
