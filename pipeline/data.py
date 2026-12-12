"""
data.py — load the training set from either the original zip or an extracted folder.

Layout expected (both forms):   <root>/<label>/<signId>_<trackId>_<frameId>.png
`track` = one physical sign filmed over 30 consecutive frames. Frames of one
track are near-duplicates, so they must never be split between train and
validation (that would leak and inflate scores). We return a group id per image.
"""

import pathlib
import zipfile

import numpy as np

from .config import CLASS_NAMES
from .images import decode_image


def _decode(buf):
    img = decode_image(buf)                 # same decoder as predict.py
    assert img is not None
    return img


def _items(path):
    path = pathlib.Path(path)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for n in sorted(zf.namelist()):
                if n.lower().endswith(".png"):
                    yield n, zf.read(n)
    else:
        if not path.is_dir():
            raise FileNotFoundError(path)
        for p in sorted(path.rglob("*.png")):
            yield p.relative_to(path).as_posix(), p.read_bytes()


def load_training_set(path, *extra_paths):
    """Return (images, labels, groups, names) from labelled folders or ZIP files."""
    images, labels, groups, names = [], [], [], []
    for root in (path, *extra_paths):
        for n, buf in _items(root):
            parts = n.split("/")
            label = int(parts[-2])
            if label not in CLASS_NAMES:
                raise ValueError(f"Unknown class {label} for {n}")
            track = parts[-1].split("_")[1]
            images.append(_decode(buf))
            labels.append(label)
            groups.append(f"{label}_{track}")
            names.append(parts[-1])
    return images, np.array(labels), np.array(groups), names
