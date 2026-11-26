"""
free_select.py - promote judge-1 finalists (Codex rule, codex/free_r3_pair_answer.md) and write their pipeline runs.

    py -3.13 -m Techniques.free_select <folds> <name>      (from Abdallah/; folds = all | tune)

Per family, among the 5-class settings scored on <folds>: at most two finalists = the lowest "outside the pair" mistakes
(mistakes judge 2 cannot fix) and the lowest total mistakes; if both rules pick the same setting, the next-best by
outside-pair mistakes. The shipped judge 1 is always kept.
folds=tune (screened families): writes free/jobs_<name>_confirm.json (finalists on all 25 folds, with inner scores).
folds=all: writes free/jobs_<name>_inner.json (inner scores) and free/jobs_<name>_pipes.json (each finalist as judge 1,
judge 2 frozen = round-3 best three + templates, combiner logistic C=1 refitted for that judge 1).
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from Techniques import free  # noqa: E402
from Techniques.free_jobs import J2_BEST, S1_SHIP  # noqa: E402

KEYS = ("task", "fs", "family", "prep", "policy", "params")


def screened(r):
    """Families Codex sent through the 5-fold screen first."""
    return r["family"] in ("hgb", "cat", "rf", "et")             # rf / et on T / Tp too (DEV5; Codex s1 round-1 review)


def finalists(folds):
    rows = [free.jload(p) for p in free.jglob(free.OUT)]
    rows = [r for r in rows if r["task"] == "s1" and r.get("folds") == folds and (folds != "tune" or screened(r))]
    out = {}
    for fam in sorted({r["family"] for r in rows}):
        rs = [r for r in rows if r["family"] == fam]
        by_out = sorted(rs, key=lambda r: (r["outside_pair"], r["errors"]))
        by_all = sorted(rs, key=lambda r: (r["errors"], r["outside_pair"]))
        pick = [by_out[0]]
        second = by_all[0] if free.tag(by_all[0]) != free.tag(by_out[0]) else (by_out[1] if len(by_out) > 1 else None)
        if second is not None:
            pick.append(second)
        out[fam] = [{k: r[k] for k in KEYS} for r in pick]       # on all folds, rf / et hog finalists and T / Tp settings compete together
    return out


def main():
    folds, name = sys.argv[1], sys.argv[2]
    fin = finalists(folds)
    for fam, js in fin.items():
        print(fam, [(j["fs"], j["prep"], j["params"]) for j in js])
    out = HERE / "free"
    if folds == "tune":
        jobs = [{**j, "folds": "all", "mode": "both"} for js in fin.values() for j in js]
        (out / f"jobs_{name}_confirm.json").write_text(json.dumps(jobs, indent=0))
        print(len(jobs), "confirmation jobs")
        return
    cands = [S1_SHIP] + [j for js in fin.values() for j in js if free.tag({**j, "folds": "all"}) != free.tag({**S1_SHIP, "folds": "all"})]
    (out / f"jobs_{name}_inner.json").write_text(json.dumps([{**j, "folds": "all", "mode": "inner"} for j in cands], indent=0))
    specs = [{"kind": "pipe", "name": f"judge 1 = {j['family']} {j['fs']} {' > '.join(j['prep']) or 'raw'} {j['policy']} {j['params']}",
              "j1": j, "j2": J2_BEST, "C": 1.0, "how": "stack", "j1_input": True, "folds": "all"} for j in cands]
    (out / f"jobs_{name}_pipes.json").write_text(json.dumps(specs, indent=0))
    print(len(cands), "judge-1 candidates ->", len(specs), "pipelines")


if __name__ == "__main__":
    main()
