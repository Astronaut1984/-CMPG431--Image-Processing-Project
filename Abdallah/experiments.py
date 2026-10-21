"""
experiments.py — extra ablations beyond evaluate.py's standard A..E table.

    python experiments.py --data "<Training Set.zip>" --which svm_grid

Each experiment prints one line per variant and saves results/<which>.json.
Screening uses 1 CV shuffle; finalists are re-checked with 3 shuffles.
"""

import argparse
import json

import evaluate as E
import features as F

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


EXPERIMENTS = {"confirm": confirm, "confirm2": confirm2, "svm_grid": svm_grid, "recheck": recheck, "recheck2": recheck2, "hog64": hog64}
SETS = {"confirm": ("s1", "s1_lbp", "s1_signed_lbp", "digit", "digit_v2"),
        "confirm2": ("s1_signed_lbp", "s1_signed_lbpsqrt", "s1_redsigned_lbp", "digit_v2"),
        "svm_grid": ("s1", "digit"), "recheck": ("s1", "digit", "symbol"),
        "recheck2": ("s1", "digit", "symbol", "digit+symbol"), "hog64": ("s1_64", "digit")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--which", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()
    ctx = E.prepare(args.data, SETS[args.which])
    res = {}
    for name, cfg in EXPERIMENTS[args.which](ctx, args.seeds).items():
        res[name] = E.score(ctx, cfg, args.seeds)
        E.show(name, res[name])
    (E.HERE / "results" / f"{args.which}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
