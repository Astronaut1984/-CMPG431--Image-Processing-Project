"""
experiments.py — extra ablations beyond evaluate.py's standard A..E table.

    python -m research.experiments --data "<Training Set>" --which svm_grid   (from Abdallah/)

Each experiment prints one line per variant and saves research/results/<which>.json.
Screening uses 1 CV shuffle; finalists are re-checked with 3 shuffles.
"""

import argparse
import json

from research import evaluate as E
from research import sweep as S
from research.variants import FEATURE_SETS

N1, N2 = 1800, 2604          # feature lengths -> gamma="scale" equals 1/N after scaling


def svm_grid(ctx, seeds):
    base = E.standard_configs(ctx["kind"])["D_two_stage"]
    out = {}
    for C in (3, 10, 30):
        for m in (0.5, 1, 2):
            out[f"stage1 C={C} gamma={m}x"] = dict(base, C1=C, g1=m / N1)
    for C in (3, 30):
        for m in (0.5, 2):
            out[f"stage2 C={C} gamma={m}x"] = dict(base, C2=C, g2=m / N2)
    return out


def recheck(ctx, seeds):
    """Upgrades suggested in the second Codex review (all on top of config F)."""
    F_ = E.standard_configs(ctx["kind"])["F_E+multicrop"]
    return {
        "F  baseline (binary digit spec)":     F_,
        "G1 3-class spec 0/1/2, symbol feats": dict(F_, s2="symbol", spec=(0, 1, 2)),
        "G2 3-class spec 0/1/2, digit feats":  dict(F_, spec=(0, 1, 2)),
        "H1 linear stage 1, C=0.01":           dict(F_, kind1="linear", C1=0.01),
        "H2 linear stage 1, C=0.1":            dict(F_, kind1="linear", C1=0.1),
        "I1 PCA 192 both stages":              dict(F_, pca1=192, pca2=192),
        "I2 PCA 128 both stages":              dict(F_, pca1=128, pca2=128),
    }


def recheck2(ctx, seeds):
    """Follow-ups: PCA-192 base + binary specialists on other zoomed features."""
    P = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192)
    return {
        "K1 PCA192, binary spec, symbol":       dict(P, s2="symbol"),
        "K2 PCA192, binary spec, digit+symbol": dict(P, s2="digit+symbol"),
        "K3 PCA192, no threshold tuning":       dict(P, tune_t=False),
    }


def hog64(ctx, seeds):
    F_ = E.standard_configs(ctx["kind"])["F_E+multicrop"]
    return {"J  64px stage-1 HOG, PCA192": dict(F_, s1="s1_64", pca1=192, pca2=192)}


def confirm(ctx, seeds):
    """Full two-stage cascade, 3 shuffles: sweep winners vs the current pipeline."""
    P = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192)
    return {
        "P0 current (s1 + digit)":            P,
        "P1 s1 + digit_v2":                   dict(P, s2="digit_v2"),
        "P2 s1_lbp + digit_v2":               dict(P, s1="s1_lbp", s2="digit_v2"),
        "P3 s1_signed_lbp + digit_v2":        dict(P, s1="s1_signed_lbp", s2="digit_v2"),
    }


def confirm2(ctx, seeds):
    """Round-2 candidates on top of the confirmed winner P3."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {
        "P3 confirmed winner":                 P3,
        "P4 P3 + sqrt LBP":                    dict(P3, s1="s1_signed_lbpsqrt"),
        "P5 signed HOG on red only":           dict(P3, s1="s1_redsigned_lbp"),
        "P6 P3 without threshold tuning":      dict(P3, tune_t=False),
        "P7 P3 with C=3 (both stages)":        dict(P3, C1=3, C2=3),
    }


# round 3 (methods.py): screening leaders, registered as feature sets for the full cascade
FEATURE_SETS["s1_p3_gabor"] = S.build(dict(S.P3B, blocks=("gabor",)))
FEATURE_SETS["s1_p3_blackhat"] = S.build(dict(S.P3B, channels=S.P3B["channels"] + ("blackhat:s18",)))
FEATURE_SETS["s1_p3_redclose"] = S.build(dict(S.P3B, channels=("gray:s18", "redclose:s18")))
FEATURE_SETS["digit_v2_bh"] = S.build2(dict(S.D2, whole=dict(channels=("blackhat:s18",))))
FEATURE_SETS["s1_p3_ltp"] = S.build(dict(channels=S.P3B["channels"], blocks=("ltp",)))    # LTP instead of LBP
FEATURE_SETS["s1_p3_lpq"] = S.build(dict(channels=S.P3B["channels"], blocks=("lpq",)))    # LPQ instead of LBP


def confirm3(ctx, seeds):
    """Round 3: stage-1 screening leaders through the full two-stage cascade."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {
        "P3 final":                            P3,
        "Q1 P3 + Gabor (stage 1)":             dict(P3, s1="s1_p3_gabor"),
        "Q2 P3 + black-hat HOG (stage 1)":     dict(P3, s1="s1_p3_blackhat"),
        "Q3 P3, HOG on closed redness":        dict(P3, s1="s1_p3_redclose"),
    }


def confirm3b(ctx, seeds):
    """Digit transplant (augment.transplant) in stage-1 training only; stage 2 keeps the plain
    pool, because transplants hurt the 20/30 specialist in screening. Compare with confirm3's P3
    (same folds, same features, same base pool)."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {"Q4 P3 + transplant x5, stage 1 only":
            dict(P3, aug_mask=P3["aug_mask"] | (ctx["kind"] == "tp20"), aug_mask2=P3["aug_mask"])}


def confirm3c(ctx, seeds):
    """Speed 20/30 specialist that also sees a black-hat HOG of the whole sign (pair screening
    27 vs 32). Compare with confirm3's P3."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {"Q5 P3, specialist + black-hat HOG of the sign": dict(P3, s2="digit_v2_bh")}


def confirm3d(ctx, seeds):
    """P3 vs the black-hat specialist (Q5) on NEW shuffles: run with --first-seed 3."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {"P3 final": P3, "Q5 P3, specialist + black-hat HOG of the sign": dict(P3, s2="digit_v2_bh")}


def confirm3e(ctx, seeds):
    """Codex review suggestions, one setting each fixed in advance: LBP replaced by local ternary
    patterns (t = 5) or by local phase quantisation (7 x 7). Shuffles 1-3: compare with confirm3's P3."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    return {"Q6 P3 with LTP instead of LBP": dict(P3, s1="s1_p3_ltp"),
            "Q7 P3 with LPQ instead of LBP": dict(P3, s1="s1_p3_lpq")}


def confirm4(ctx, seeds):
    """Round 4: ideas 1-3 of the open review (Docs 7.13), each alone, plan fixed in Docs 7.14.
    Every config is also scored on the frozen challenge set (challenge.py)."""
    P3 = dict(E.standard_configs(ctx["kind"])["F_E+multicrop"], pca1=192, pca2=192,
              s1="s1_signed_lbp", s2="digit_v2")
    rare, defect2 = ctx["kind"] == "rare", ctx["kind"] == "defect2"
    return {
        "P3 final":                               P3,
        "R1 realistic training defects":          dict(P3, aug_mask=rare | defect2),
        "R2 specialist averaged over 3 crops":    dict(P3, tta=True),
        "R3 stage-1 + stage-2 scores combined":   dict(P3, fusion=True),
    }


def confirm4b(ctx, seeds):
    """Rule 3 of the round-4 plan: the two ideas that passed on shuffles 0-2 (R1, R3), re-checked
    on NEW shuffles 3-5, plus both together (added after seeing round-4 results)."""
    c = confirm4(ctx, seeds)
    both = dict(c["R1 realistic training defects"], fusion=True)
    return {"P3 final": c["P3 final"], "R1 realistic training defects": c["R1 realistic training defects"],
            "R3 stage-1 + stage-2 scores combined": c["R3 stage-1 + stage-2 scores combined"],
            "R1+R3 both": both}


def confirm4c(ctx, seeds):
    """R1 and R3 together on the original shuffles 0-2 (to compare with confirm4)."""
    return {"R1+R3 both": confirm4b(ctx, seeds)["R1+R3 both"]}


EXPERIMENTS = {"confirm": confirm, "confirm2": confirm2, "svm_grid": svm_grid, "recheck": recheck,
               "recheck2": recheck2, "hog64": hog64, "confirm3": confirm3, "confirm3b": confirm3b,
               "confirm3c": confirm3c, "confirm3d": confirm3d, "confirm3e": confirm3e,
               "confirm4": confirm4, "confirm4b": confirm4b, "confirm4c": confirm4c}
FIRST_SEED = {"confirm3d": 3, "confirm4b": 3}                 # default first shuffle when --first-seed is not given
TRANSPLANT = {"confirm3b": 5}                 # digit transplants per Speed 20 image and direction
ROUND4 = {"confirm4", "confirm4b", "confirm4c"}                         # realistic-defect pool + challenge set + extra crops
SETS = {"confirm": ("s1", "s1_lbp", "s1_signed_lbp", "digit", "digit_v2"),
        "confirm2": ("s1_signed_lbp", "s1_signed_lbpsqrt", "s1_redsigned_lbp", "digit_v2"),
        "svm_grid": ("s1", "digit"), "recheck": ("s1", "digit", "symbol"),
        "recheck2": ("s1", "digit", "symbol", "digit+symbol"), "hog64": ("s1_64", "digit"),
        "confirm3": ("s1_signed_lbp", "s1_p3_gabor", "s1_p3_blackhat", "s1_p3_redclose", "digit_v2"),
        "confirm3b": ("s1_signed_lbp", "digit_v2"), "confirm3c": ("s1_signed_lbp", "digit_v2_bh"),
        "confirm3d": ("s1_signed_lbp", "digit_v2", "digit_v2_bh"),
        "confirm3e": ("s1_p3_ltp", "s1_p3_lpq", "digit_v2"), "confirm4": ("s1_signed_lbp", "digit_v2"),
        "confirm4b": ("s1_signed_lbp", "digit_v2"), "confirm4c": ("s1_signed_lbp", "digit_v2")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--which", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--first-seed", type=int, default=None,
                    help="shuffles first_seed .. first_seed+seeds-1 (default: FIRST_SEED or 0)")
    args = ap.parse_args()
    ctx = E.prepare(args.data, SETS[args.which], k_transplant=TRANSPLANT.get(args.which, 0),
                    round4=args.which in ROUND4)
    res = {}
    for name, cfg in EXPERIMENTS[args.which](ctx, args.seeds).items():
        first = FIRST_SEED.get(args.which, 0) if args.first_seed is None else args.first_seed
        res[name] = E.score(ctx, cfg, args.seeds, first)
        E.show(name, res[name])
    (E.HERE / "results" / f"{args.which}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
