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

from features import decode_image


def _decode(buf):
    img = decode_image(buf)                 # same decoder as predict.py
    assert img is not None
    return img


def load_training_set(path):
    """Return (images, labels, groups, names). `path` = zip file or folder."""
    path = pathlib.Path(path)
    items = []                                      # (relative name, bytes)
    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for n in sorted(zf.namelist()):
                if n.lower().endswith(".png"):
                    items.append((n, zf.read(n)))
    else:
        for p in sorted(path.rglob("*.png")):
            items.append((p.relative_to(path).as_posix(), p.read_bytes()))

    images, labels, groups, names = [], [], [], []
    for n, buf in items:
        parts = n.split("/")
        label = int(parts[-2])
        track = parts[-1].split("_")[1]
        images.append(_decode(buf))
        labels.append(label)
        groups.append(f"{label}_{track}")
        names.append(parts[-1])
    return images, np.array(labels), np.array(groups), names
