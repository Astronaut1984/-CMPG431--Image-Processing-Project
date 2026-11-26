"""Round 3: combinations of the best stage-1 pieces from round 1, with a wider SVM grid."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from Techniques import screen as S, feats as F

GRID3 = [("svm", k, C, g, "rbf") for k in (192, 256, 384) for C in (3, 10) for g in (0.5, 1)]
H, R, L = ("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)
EXTRA = [("hu",), ("zernike", 10)]
COMBOS = {
    **{f"c_{c}": F.recipe(contrast=c) for c in ("eqclahe", "eqclahe:1:4", "eqclahe:1:8", "eqclahe:2:8", "eqclahe:3:4", "clahe:1:8", "clahe:1:4", "clahe:2:8")},
    "c_eqclahe+ltp10": F.recipe(contrast="eqclahe", blocks=[H, R, ("ltp", 2, 4, 10)]),
    "c_eqclahe+hu+zern": F.recipe(contrast="eqclahe", blocks=[H, R, L] + EXTRA),
    "c_eqclahe+blackhat": F.recipe(contrast="eqclahe", blocks=[H, R, L, ("hog", "blackhat", 8, 9, False)]),
    "c_clahe18+hu+zern": F.recipe(contrast="clahe:1:8", blocks=[H, R, L] + EXTRA),
    "c_eqclahe+ltp10+hu+zern": F.recipe(contrast="eqclahe", blocks=[H, R, ("ltp", 2, 4, 10)] + EXTRA),
    "c_eqclahe_crop18": F.recipe(contrast="eqclahe", crop=0.18),
}
for name, rec in COMBOS.items():
    S.run("s1", rec, GRID3, name=name)
