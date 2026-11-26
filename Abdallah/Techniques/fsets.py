"""
fsets.py - named feature sets for the free model search. "a+b" joins two sets side by side.

Each set is either a Techniques.feats recipe (dict) or a function img -> vector (crop keyword optional).
Sets are added as the model families ask for them (Codex design rounds in codex/free_r*.md).
"""
import threading

import numpy as np

from Techniques import feats as F

H = ("hog", "gray", 8, 18, True)
R = ("hog", "red", 8, 18, True)
L = ("lbp", 2, 4)

HSV = ("chist", "hsv", 8, 2)                                              # 8 bins x 3 channels x 2x2 cells = 96
REG = {
    # ---- 5-class sets (names from the Codex design, codex/free_r0_answer.md)
    "hog": F.BASE,                                                        # R: today's judge-1 features (4,544)
    "hog_eqclahe": F.recipe(contrast="eqclahe:1:8"),
    "U": F.recipe(blocks=[("hog", "gray", 8, 9, False), ("hog", "red", 8, 9, False), ("lbp", 1, 2), HSV]),          # 2,132
    "T": F.recipe(blocks=[("hog", "gray", 16, 9, False), ("hog", "red", 16, 9, False), HSV, ("hu",),
                          ("thumb", "gray", 8), ("thumb", "red", 8), ("thumb", "blue", 8)]),                         # 590
    "Tp": F.recipe(blocks=[("hog", "gray", 16, 9, False), ("hog", "red", 16, 9, False), HSV, ("hu",),
                           ("thumb", "gray", 8), ("thumb", "red", 8), ("thumb", "blue", 8), ("lbp", 1, 2)]),         # 826
}
BLOCKS = {"hog": [1800, 1800, 944], "U": [900, 900, 236, 96], "lefthog": [432], "lefthog+lbpleft": [432, 236]}             # descriptor block sizes (for per-block L1 / chi2)


def _opinion(name):
    from exploration import opinions as O
    return getattr(O, name)


_TL = threading.local()


def dsift_feat(img, crop=0.15):
    """Dense RootSIFT of the aligned left digit (768) = exploration.opinions.dsift_left_feat, with one SIFT object
    per thread (the original shares one global object, unsafe under the threaded feature extraction)."""
    import cv2
    from exploration import opinions as O
    if not hasattr(_TL, "sift"):
        _TL.sift = cv2.SIFT_create()
    left, _, _ = O._windows(img, crop)
    g = cv2.resize(np.uint8(np.clip(left, 0, 1) * 255), (48, 64), interpolation=cv2.INTER_LINEAR)
    kps = [cv2.KeyPoint(float(x), float(y), 16) for y in (12, 32, 52) for x in (14, 34)]
    _, d = _TL.sift.compute(g, kps)
    d = np.zeros((6, 128), np.float32) if d is None or len(d) != 6 else d
    d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6))
    return d.ravel().astype(np.float32)


FUN = {
    # ---- Speed 20 vs 30 sets (digit-zoomed)
    "digit": lambda: _opinion("digit_feat"),                             # today's specialist (4,260)
    "anchor": lambda: _opinion("anchor_feat"),                           # anchored left digit (1,548)
    "ink": lambda: _opinion("ink_thumb"),                                # 16x12 aligned left-digit ink (192)
    "struct": lambda: _opinion("struct_feat"),                           # zoning / projections / crossings (83)
    "lbpleft": lambda: _opinion("lbpleft_feat"),                         # LBP of the left digit (236)
    "lefthog": lambda: (lambda img, crop=0.15: _opinion("digit_feat")(img, crop)[:432]),   # fixed-window left-digit HOG (432)
    "dsift": lambda: dsift_feat,                                         # dense RootSIFT of the aligned left digit (768)
}
ALIAS = {"D": "digit+anchor", "Q": "lefthog+ink+struct"}                  # D = 5,808 (digit 4,260 + anchor 1,548), Q = 707
# round-2 probes (Codex, codex/free_r1_pair_answer.md): lefthog+anchor 1,980; Q+lbpleft 943; dsift+struct 851


def get(name):
    name = ALIAS.get(name, name)
    if "+" in name:
        parts = [get(p) for p in name.split("+")]
        return lambda img, crop=None: np.concatenate([np.asarray(f(img, crop=crop), np.float32).ravel() for f in parts])
    if name in REG:
        return F.build(REG[name])
    if name in FUN:
        f = FUN[name]()
        return lambda img, crop=None: np.asarray(f(img) if crop is None else f(img, crop=crop), np.float32).ravel()
    raise KeyError(name)
