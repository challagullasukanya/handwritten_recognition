"""Image cleaning and character segmentation (used by BOTH training and the app)."""
import cv2
import numpy as np


def to_model_input(ink):
    """Turn one character (white ink on black) into the 28x28 image the CNN expects."""
    ys, xs = np.nonzero(ink > 50)
    if len(xs) == 0:
        return np.zeros((28, 28), np.uint8)
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    side = max(h, w)
    if side > 40:  # thicken pen strokes so they survive shrinking
        k = side // 24
        pad = np.pad(crop, k)
        crop = cv2.dilate(pad, np.ones((k, k), np.uint8))
        h, w = crop.shape
        side = max(h, w)
    square = np.zeros((side, side), np.uint8)  # keeps the shape's proportions
    top, left = (side - h) // 2, (side - w) // 2
    square[top:top + h, left:left + w] = crop
    small = cv2.resize(square, (24, 24), interpolation=cv2.INTER_AREA)
    small = cv2.normalize(small, None, 0, 255, cv2.NORM_MINMAX) if small.max() else small
    return np.pad(small, 2).astype(np.uint8)


def binarize(bgr):
    """Grayscale -> denoise -> remove shadows -> black/white with WHITE writing."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 1600 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.medianBlur(gray, 3)
    if np.median(gray) < 127:  # light writing on a dark background
        gray = 255 - gray
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((51, 51), np.uint8))
    ink = cv2.subtract(background, gray)
    if ink.max() < 40:  # blank page
        return np.zeros_like(gray)
    _, mask = cv2.threshold(ink, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def segment(mask):
    """Find characters. Returns lines; each line is a list of (x, y, w, h) boxes."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = [tuple(map(int, s[:4])) for s in stats[1:count] if s[4] >= 30]  # drop specks
    if not boxes:
        return []
    typical = np.percentile([max(b[2], b[3]) for b in boxes], 75)
    # 1) group boxes into text lines by vertical position
    lines = []
    for b in sorted(boxes, key=lambda b: b[1] + b[3] / 2):
        centre = b[1] + b[3] / 2
        if lines and centre - np.mean([c[1] + c[3] / 2 for c in lines[-1]]) < typical * 0.7:
            lines[-1].append(b)
        else:
            lines.append([b])
    # 2) inside a line, join pieces stacked above each other (dot of i, two bars of =)
    result = []
    for line in lines:
        merged = []
        for x, y, w, h in sorted(line):
            if merged:
                px, py, pw, ph = merged[-1]
                overlap = min(px + pw, x + w) - max(px, x)
                if overlap > 0.5 * min(pw, w):
                    nx, ny = min(px, x), min(py, y)
                    merged[-1] = (nx, ny, max(px + pw, x + w) - nx, max(py + ph, y + h) - ny)
                    continue
            merged.append((x, y, w, h))
        result.append(merged)
    return result
