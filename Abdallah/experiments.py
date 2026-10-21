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


EXPERIMENTS = {"svm_grid": svm_grid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--which", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=1)
    args = ap.parse_args()
    ctx = E.prepare(args.data)
    res = {}
    for name, cfg in EXPERIMENTS[args.which](ctx, args.seeds).items():
        res[name] = E.score(ctx, cfg, args.seeds)
        E.show(name, res[name])
    (E.HERE / "results" / f"{args.which}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
