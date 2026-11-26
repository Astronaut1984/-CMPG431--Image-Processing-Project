"""Round 1: classifier tuning on the shipped stage-1 features, then feature/preprocessing variants (stage-1 screen)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from Techniques import screen as S, feats as F

B = F.BASE
part = sys.argv[1] if len(sys.argv) > 1 else "clf"
if part == "clf":
    specs = [("svm", k, C, g, "rbf") for k in (64, 128, 192, 256, 384) for C in (3, 10, 30) for g in (0.5, 1, 2)]
    specs += [("svm", 192, C, 1, "rbf") for C in (1, 100)] + [("svm", 192, 10, g, "rbf") for g in (0.25, 4)]
    specs += [("svm", k, C, g, "poly") for k in (192,) for C in (1, 10) for g in (0.5, 1, 2)]
    specs += [("logreg", k, C) for k in (96, 192, 384) for C in (0.001, 0.01, 0.1, 1)]
    specs += [("linsvm", k, C) for k in (192, 384) for C in (0.001, 0.01, 0.1)]
    specs += [("knn", k, n, w) for k in (32, 64, 128) for n in (1, 5, 15) for w in ("distance",)]
    specs += [("lda_knn", k, n) for k in (64, 128, 192, 384) for n in (1, 5, 15)]
    specs += [("lda", k, sh) for k in (128, 384) for sh in ("auto", 0.1, 0.5)]
    specs += [("mlp", k, h, a) for k in (192,) for h in ((256,), (512,), (256, 128)) for a in (1e-4, 1e-2, 1)]
    S.run("s1", B, specs, name="base")
    S.run("s1", B, [("rf", "raw", 400, mf) for mf in ("sqrt", 0.05, 0.15)] + [("et", "raw", 400, mf) for mf in ("sqrt", 0.05, 0.15)], name="base", kmax=8)
    S.run("s1", B, [("cat", 192, it, d, lr) for it, lr in ((300, .1), (800, .05)) for d in (4, 6)], name="base")

H, R, L = ("hog", "gray", 8, 18, True), ("hog", "red", 8, 18, True), ("lbp", 2, 4)
SMALL = [("svm", 192, 10, 1, "rbf"), ("svm", 192, 3, 1, "rbf"), ("svm", 192, 30, 1, "rbf"),
         ("svm", 192, 10, 0.5, "rbf"), ("svm", 256, 10, 1, "rbf"), ("svm", 128, 10, 1, "rbf")]
VARIANTS = {
    **{f"crop{c}": F.recipe(crop=c) for c in (0.10, 0.12, 0.18, 0.20)},
    **{f"size{s}": F.recipe(size=s) for s in (40, 56, 64)},
    **{f"contrast_{c}": F.recipe(contrast=c) for c in ("none", "clahe:2:4", "clahe:1:8", "clahe:4:4", "stretch", "eqclahe")},
    **{f"denoise_{d}": F.recipe(denoise=d) for d in ("median", "bilateral", "gauss", "unsharp")},
    "align_red": F.recipe(align="red"),
    "hog_cell6": F.recipe(blocks=[("hog", "gray", 6, 18, True), ("hog", "red", 6, 18, True), L]),
    "hog_bins12s": F.recipe(blocks=[("hog", "gray", 8, 12, True), ("hog", "red", 8, 12, True), L]),
    "hog_bins9u": F.recipe(blocks=[("hog", "gray", 8, 9, False), ("hog", "red", 8, 9, False), L]),
    "hog_cell12": F.recipe(blocks=[("hog", "gray", 12, 18, True), ("hog", "red", 12, 18, True), L]),
    "red_to_sat": F.recipe(blocks=[H, ("hog", "sat", 8, 18, True), L]),
    "red_to_laba": F.recipe(blocks=[H, ("hog", "laba", 8, 18, True), L]),
    "plus_blue": F.recipe(blocks=[H, R, L, ("hog", "blue", 8, 9, False)]),
    "plus_blackhat": F.recipe(blocks=[H, R, L, ("hog", "blackhat", 8, 9, False)]),
    "lbp_r1": F.recipe(blocks=[H, R, ("lbp", 1, 4)]),
    "lbp_r3": F.recipe(blocks=[H, R, ("lbp", 3, 4)]),
    "lbp_g6": F.recipe(blocks=[H, R, ("lbp", 2, 6)]),
    "lbp_multi": F.recipe(blocks=[H, R, ("lbp", 1, 4), ("lbp", 2, 4), ("lbp", 3, 4)]),
    **{f"ltp_t{t}": F.recipe(blocks=[H, R, ("ltp", 2, 4, t)]) for t in (2, 5, 10)},
    "no_lbp": F.recipe(blocks=[H, R]),
    "plus_chist_hsv2": F.recipe(blocks=[H, R, L, ("chist", "hsv", 8, 2)]),
    "plus_chist_hsv4": F.recipe(blocks=[H, R, L, ("chist", "hsv", 8, 4)]),
    "plus_chist_lab3": F.recipe(blocks=[H, R, L, ("chist", "lab", 8, 3)]),
    "plus_gabor_2x4g4": F.recipe(blocks=[H, R, L, ("gabor", 2, 4, 4)]),
    "plus_gabor_3x8g4": F.recipe(blocks=[H, R, L, ("gabor", 3, 8, 4)]),
    "plus_gabor_3x6g6": F.recipe(blocks=[H, R, L, ("gabor", 3, 6, 6)]),
    "plus_hu": F.recipe(blocks=[H, R, L, ("hu",)]),
    "plus_zernike10": F.recipe(blocks=[H, R, L, ("zernike", 10)]),
    "plus_thumb12": F.recipe(blocks=[H, R, L, ("thumb", "gray", 12)]),
    "plus_redthumb12": F.recipe(blocks=[H, R, L, ("thumb", "red", 12)]),
    "plus_proj16": F.recipe(blocks=[H, R, L, ("proj", "gray", 16)]),
}
if part == "feat":
    for name, rec in VARIANTS.items():
        S.run("s1", rec, SMALL, name=name)
if part == "copies":               # does training on copies change the ranking? (base only)
    S.run("s1", B, SMALL[:3], copies=True, name="base+copies")
if part == "ring":
    from exploration import codex_s1 as CX
    S.run("s1", {"fn": "exploration.codex_s1.ring_aligned"}, SMALL, name="ring_aligned", feature_fn=CX.ring_aligned)
    S.run("s1", {"fn": "exploration.codex_s1.phog"}, SMALL[:3], name="phog", feature_fn=CX.phog)
    S.run("s1", {"fn": "exploration.codex_s1.cohog"}, SMALL[:3], name="cohog", feature_fn=CX.cohog)
