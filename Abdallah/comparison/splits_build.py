"""
splits_build.py - judge Ali's 10 splits and build the full set of splits both pipelines run on.

    py -3.13 -m comparison.splits_build          (from Abdallah/)

No model result is used anywhere here: only the damage labels (research/results/defect_labels.csv).

Three families of splits, 43 in total. Each split = one test (whole signs) + 5 folds over the rest.
- "ali"    : Ali's 10 splits (ali/splits/split_1..10), converted to our sign ids. 35 test signs (15%).
- "locked" : our locked test (research/splits/locked_test.json) with its 3 frozen fold shuffles.
- "new"    : 10 NEW tests x the same 3 fold shuffle seeds = 30 splits. Each new test follows the
             locked test's rule (Speed 20: 2 of 7 signs; other classes 20% of their signs; damage
             mix close to the class's; every common damage label present) with two changes so the
             10 tests differ from each other:
               * the Speed 20 pair is never reused (21 pairs exist; the locked test's pair is excluded);
               * signs already tested (in the locked test or an earlier new test) cost extra, so
                 over the 11 tests almost every sign gets tested about twice.
             Search per class: 2,000 random draws (seeded), best one improved by single swaps.
             Folds: the locked test's fold rule (research/splits.py make_folds), seeds 0, 1, 2.

Writes comparison/splits/all_splits.json and comparison/results/ali_splits_judgement.{json,md}.
"""
import csv
import itertools
import json
import pathlib

import numpy as np

from research.splits import KINDS, covered_ok, distance, make_folds, sign_profiles

ABD = pathlib.Path(__file__).resolve().parent.parent
ALI = ABD.parent / "ali" / "splits"
OUT = ABD / "comparison"
LABELS = ABD / "research" / "results" / "defect_labels.csv"
NAMES = {0: "Speed 20", 1: "Speed 30", 2: "No trucks", 3: "Priority", 4: "Straight"}
N_NEW, DRAWS, REUSE_COST, FOLD_SEEDS = 10, 2000, 0.05, (0, 1, 2)


def ali_track(row):
    """Ali's track_id '00010_00033' with label 2 -> our id '2_00033'."""
    return f"{int(row['label'])}_{row['track_id'].split('_')[1]}"


def read_ali(signs):
    splits = []
    for i in range(1, 11):
        d = ALI / f"split_{i}"
        test = sorted({ali_track(r) for r in csv.DictReader(open(d / "test.csv", encoding="utf-8"))})
        fold_of, issues = {}, []
        for k in range(1, 6):
            val = {ali_track(r) for r in csv.DictReader(open(d / f"fold_{k}_val.csv", encoding="utf-8"))}
            tr = {ali_track(r) for r in csv.DictReader(open(d / f"fold_{k}_train.csv", encoding="utf-8"))}
            if val & tr:
                issues.append(f"fold {k}: {len(val & tr)} signs in both train and val")
            if (val | tr) & set(test):
                issues.append(f"fold {k}: test signs inside the fold files")
            for t in val:
                if t in fold_of:
                    issues.append(f"{t} validated in folds {fold_of[t]} and {k}")
                fold_of[t] = k
        pool = set(signs) - set(test)
        if set(fold_of) != pool:
            issues.append(f"{len(pool - set(fold_of))} pool signs never validated, {len(set(fold_of) - pool)} unknown")
        photos = sum(1 for _ in csv.DictReader(open(d / "test.csv", encoding="utf-8")))
        splits.append({"id": f"ali_{i:02d}", "family": "ali", "test_id": f"ali_{i:02d}", "shuffle": 0,
                       "test_tracks": test, "fold_of_track": dict(sorted(fold_of.items())),
                       "issues": issues, "test_photos_in_csv": photos})
    return splits


def class_arrays(signs, c, exclude=()):
    tracks = np.array(sorted(t for t, v in signs.items() if v[0] == c and t not in exclude))
    return tracks, np.stack([signs[t][1] for t in tracks]), np.array([signs[t][2] for t in tracks], float)


def test_quality(signs, test):
    """Per class: test signs, photos and damage distance to the whole class (same distance as the locked-test rule)."""
    out = {}
    for c in range(5):
        tracks, C, P = class_arrays(signs, c)
        sel = np.isin(tracks, test)
        target = C.sum(0) / P.sum()
        out[c] = {"signs": int(sel.sum()), "of": len(tracks), "photos": int(P[sel].sum()),
                  "distance": distance(C[sel].sum(0), P[sel].sum(), target) if sel.any() else None,
                  "coverage_ok": covered_ok(C[sel].sum(0), C.sum(0)) if sel.any() else False}
    return out


def fold_quality(signs, fold_of):
    """Per fold: Speed 20 signs checked, Speed 20 signs left for training, photos."""
    rows = []
    s20 = [t for t in fold_of if signs[t][0] == 0]
    for k in range(1, 6):
        val = [t for t, f in fold_of.items() if f == k]
        rows.append({"fold": k, "photos": int(sum(signs[t][2] for t in val)),
                     "speed20_checked": sum(signs[t][0] == 0 for t in val),
                     "speed20_training": sum(1 for t in s20 if fold_of[t] != k)})
    return rows


def random_reference(signs, share, n=2000, seed=7):
    """Typical damage distance of a plain random class-stratified test of this size (for comparison)."""
    rng = np.random.default_rng(seed)
    out = {}
    for c in range(5):
        tracks, C, P = class_arrays(signs, c)
        target = C.sum(0) / P.sum()
        k = max(1, int(round(share * len(tracks))))
        d = [distance(C[s].sum(0), P[s].sum(), target)
             for s in (rng.choice(len(tracks), k, replace=False) for _ in range(n))]
        out[c] = float(np.median(d))
    return out


def choose_new(signs, c, k, times, used_pairs, rng):
    tracks, C, P = class_arrays(signs, c)
    target, class_counts = C.sum(0) / P.sum(), C.sum(0)
    tt = np.array([times.get(t, 0) for t in tracks], float)

    def score(sel):
        sel = list(sel)
        s = distance(C[sel].sum(0), P[sel].sum(), target) + REUSE_COST * tt[sel].mean()
        s += 0 if covered_ok(C[sel].sum(0), class_counts) else 1e3
        if c == 0 and tuple(sorted(tracks[sel])) in used_pairs:
            s += 1e6
        return s

    if c == 0:                                   # 21 pairs only: check them all
        best = min((list(p) for p in itertools.combinations(range(len(tracks)), k)),
                   key=lambda s: (round(score(s), 12), sorted(tracks[s])))
    else:
        cands = [sorted(rng.choice(len(tracks), k, replace=False).tolist()) for _ in range(DRAWS)]
        best = min(cands, key=score)
        cur = score(best)
        while True:                               # single swaps while the score drops
            move = None
            for a in range(k):
                for b in range(len(tracks)):
                    if b in best:
                        continue
                    trial = best[:a] + [b] + best[a + 1:]
                    v = score(trial)
                    if v < cur - 1e-12:
                        move, cur = trial, v
            if move is None:
                break
            best = move
    return sorted(tracks[best].tolist())


def build_new(signs, locked):
    times = {t: 1 for t in locked}
    used_pairs = {tuple(sorted(t for t in locked if t.startswith("0_")))}
    tests = []
    for i in range(N_NEW):
        rng = np.random.default_rng(1000 + i)
        test = []
        for c in range(5):
            n_class = sum(1 for v in signs.values() if v[0] == c)
            k = 2 if c == 0 else int(round(0.2 * n_class))
            chosen = choose_new(signs, c, k, times, used_pairs, rng)
            if c == 0:
                used_pairs.add(tuple(chosen))
            test += chosen
        for t in test:
            times[t] = times.get(t, 0) + 1
        tests.append(sorted(test))
    return tests, times


def main():
    signs = sign_profiles(LABELS)
    assert len(signs) == 232 and sum(v[2] for v in signs.values()) == 6960
    (OUT / "splits").mkdir(parents=True, exist_ok=True)
    (OUT / "results").mkdir(parents=True, exist_ok=True)

    ali = read_ali(signs)
    locked_json = json.loads((ABD / "research" / "splits" / "locked_test.json").read_text())
    locked = locked_json["test_tracks"]
    folds = json.loads((ABD / "research" / "splits" / "folds.json").read_text())
    ours = [{"id": f"locked_s{s['seed']}", "family": "locked", "test_id": "locked", "shuffle": s["seed"],
             "test_tracks": locked, "fold_of_track": s["fold_of_track"]} for s in folds["shuffles"]]

    new_tests, times = build_new(signs, locked)
    for i, test in enumerate(new_tests, 1):
        for seed in FOLD_SEEDS:
            fold_of, _ = make_folds(signs, set(test), seed)
            ours.append({"id": f"new{i:02d}_s{seed}", "family": "new", "test_id": f"new{i:02d}", "shuffle": seed,
                         "test_tracks": test, "fold_of_track": dict(sorted(fold_of.items()))})

    every = ali + ours
    for s in every:                                # leak checks for every split
        assert not set(s["test_tracks"]) & set(s["fold_of_track"]), s["id"]
        assert set(s["test_tracks"]) | set(s["fold_of_track"]) == set(signs), s["id"]
    (OUT / "splits" / "all_splits.json").write_text(json.dumps({
        "about": __doc__.strip().splitlines()[0],
        "rule": "see the docstring of comparison/splits_build.py",
        "track_id": "class_track, e.g. 1_00055 = Training_Set/1/00001_00055_*.png",
        "splits": [{k: v for k, v in s.items() if k != "issues"} for s in every]}, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ the judgement
    ref15, ref20 = random_reference(signs, 0.15), random_reference(signs, 0.2)
    rows = []
    for s in every:
        q = test_quality(signs, s["test_tracks"])
        fq = fold_quality(signs, s["fold_of_track"])
        rows.append({"id": s["id"], "family": s["family"], "test_id": s["test_id"],
                     "test_signs": len(s["test_tracks"]), "test_photos": sum(signs[t][2] for t in s["test_tracks"]),
                     "per_class": q, "folds": fq, "issues": s.get("issues", [])})
    tests_by_family = {}
    for s in every:
        tests_by_family.setdefault(s["family"], {})[s["test_id"]] = set(s["test_tracks"])
    coverage = {}
    for fam, tests in tests_by_family.items():
        cnt = {t: sum(t in v for v in tests.values()) for t in signs}
        s20 = sorted({t for v in tests.values() for t in v if t.startswith("0_")})
        jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(tests.values(), 2)]
        coverage[fam] = {"tests": len(tests), "signs_never_tested": sum(v == 0 for v in cnt.values()),
                         "signs_tested_2plus": sum(v >= 2 for v in cnt.values()),
                         "speed20_signs_ever_tested": s20,
                         "mean_overlap_between_tests": float(np.mean(jac)) if jac else None}
    allnew = {**tests_by_family["new"], "locked": set(locked)}
    cnt = {t: sum(t in v for v in allnew.values()) for t in signs}
    coverage["locked+new"] = {"tests": len(allnew), "signs_never_tested": sum(v == 0 for v in cnt.values()),
                              "times_tested_histogram": {str(k): sum(v == k for v in cnt.values()) for k in range(0, 6)}}
    judgement = {"random_reference_distance_15pct": ref15, "random_reference_distance_20pct": ref20,
                 "splits": rows, "coverage": coverage}
    (OUT / "results" / "ali_splits_judgement.json").write_text(json.dumps(judgement, indent=1, default=str),
                                                               encoding="utf-8")

    md = ["# How good are the splits? (Ali's 10, our locked one, the 10 new ones)", "",
          "Damage distance = how far a test's damage mix is from its whole class (0 = identical; the "
          "locked-test rule's measure). For comparison, a plain random test of the same size has a median "
          "distance shown in the last row.", "",
          "| Split | Test signs | Photos | Speed 20 signs in test | Mean damage distance (classes 1-4) | Folds with no Speed 20 to check | Problems |",
          "|---|---:|---:|---:|---:|---:|---|"]
    seen = set()
    for r in rows:
        if r["test_id"] in seen and r["family"] != "ali":
            continue
        seen.add(r["test_id"])
        d = np.mean([r["per_class"][c]["distance"] for c in range(1, 5)])
        md.append(f"| {r['test_id']} | {r['test_signs']} | {r['test_photos']} | {r['per_class'][0]['signs']} | "
                  f"{d:.3f} | {sum(f['speed20_checked'] == 0 for f in r['folds'])} | "
                  f"{'; '.join(r['issues']) or 'none'} |")
    md.append(f"| random 15% test (median) | | | | {np.mean([ref15[c] for c in range(1, 5)]):.3f} | | |")
    md.append(f"| random 20% test (median) | | | | {np.mean([ref20[c] for c in range(1, 5)]):.3f} | | |")
    md += ["", "**Coverage across tests**", "", "| Family | Tests | Signs never tested (of 232) | Tested 2+ times | "
           "Speed 20 signs ever tested | Mean overlap between two tests |", "|---|---:|---:|---:|---|---:|"]
    for fam in ("ali", "new"):
        v = coverage[fam]
        md.append(f"| {fam} | {v['tests']} | {v['signs_never_tested']} | {v['signs_tested_2plus']} | "
                  f"{len(v['speed20_signs_ever_tested'])} of 7 | {v['mean_overlap_between_tests']:.0%} |")
    md += ["", f"Locked + new tests together: {coverage['locked+new']['signs_never_tested']} signs never tested; "
           f"times tested: {coverage['locked+new']['times_tested_histogram']}"]
    (OUT / "results" / "ali_splits_judgement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n{len(every)} splits -> {OUT / 'splits' / 'all_splits.json'}")


if __name__ == "__main__":
    main()
