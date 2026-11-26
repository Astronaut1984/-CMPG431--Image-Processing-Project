"""Round 2: the Speed 20 vs 30 specialist (pair screen, train on 20/30 originals + their copies)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from Techniques import screen as S
from exploration import opinions as O

def cat(*names):
    fs = [getattr(O, n) for n in names]
    return lambda img, crop=0.15: np.concatenate([np.asarray(f(img, crop=crop), np.float32).ravel() for f in fs])

GRID = [("svm", k, C, g, "rbf") for k in (64, 128, 192, 384) for C in (1, 10, 100) for g in (0.5, 1, 2)]
GRID += [("logreg", k, C) for k in (64, 192) for C in (0.01, 0.1, 1)] + [("lda_knn", k, n) for k in (64, 192) for n in (5, 15)]
GRID += [("svm", 192, C, 1, "poly") for C in (1, 10)] + [("mlp", 192, (256,), a) for a in (1e-2, 1)]
SMALL = [("svm", k, C, 1, "rbf") for k in (128, 192) for C in (3, 10, 30)] + [("svm", 192, 10, g, "rbf") for g in (0.5, 2)]
FEATS = {"digit": ("digit",), "anchor": ("anchor_feat",), "blackhat": ("blackhat_feat",), "struct": ("struct_feat",),
         "lbpleft": ("lbpleft_feat",), "gaborleft": ("gabor_left_feat",), "digit80": ("digit80_feat",),
         "s1": ("s1_feat",), "digit+anchor": ("digit_feat", "anchor_feat"),
         "digit+blackhat": ("digit_feat", "blackhat_feat"), "digit+anchor+blackhat": ("digit_feat", "anchor_feat", "blackhat_feat"),
         "digit+anchor+struct": ("digit_feat", "anchor_feat", "struct_feat"), "digit+s1": ("digit_feat", "s1_feat"),
         "digit+lbpleft": ("digit_feat", "lbpleft_feat"), "digit+anchor+lbpleft": ("digit_feat", "anchor_feat", "lbpleft_feat")}
for name, parts in FEATS.items():
    parts = ("digit_feat",) if parts == ("digit",) else parts
    S.run("pair", {"opinions": list(parts)}, GRID if name in ("digit", "digit+anchor") else SMALL,
          copies=True, name=name, feature_fn=cat(*parts))
