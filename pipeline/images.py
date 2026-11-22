"""
images.py — reading an image and the basic operations both stages share.
"""

import cv2
import numpy as np

from .config import CROP


def decode_image(buf):
    """Image file bytes -> 8-bit BGR array, or None if unreadable.
    Used by training AND predict.py, so gray / transparent / 16-bit files are handled the same."""
    img = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return None if img is None or img.size == 0 else img


def to_bgr(img):
    """Accept a gray, BGR or BGRA array and always return 3-channel BGR."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def crop_border(img, frac=CROP):
    """Remove `frac` of the height and width from every edge."""
    h, w = img.shape[:2]
    dy, dx = int(round(frac * h)), int(round(frac * w))
    return img[dy:h - dy, dx:w - dx]


def prepare_sign(img, size, crop=CROP, interpolation=cv2.INTER_AREA):
    """Crop the border and resize to size x size: the sign then fills the frame."""
    return cv2.resize(crop_border(to_bgr(img), crop), (size, size), interpolation=interpolation)


def redness(bgr):
    """How red each pixel is, 0..255: (R - max(G, B)) / (R + G + B), boosted x3.

    Dividing by the brightness R + G + B makes it insensitive to how bright the photo
    is, so a red ring scores about the same in shade and in sun.
    """
    f = bgr.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = (r - np.maximum(g, b)) / (b + g + r + 1.0) * 3.0
    return (np.clip(v, 0.0, 1.0) * 255).astype(np.uint8)
