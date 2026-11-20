"""
splits.py - the new locked test and folds, chosen BY RULE (idea 2).

    py -3.13 -m research.splits test  --extract locked_test        (from Abdallah/)
    py -3.13 -m research.splits folds

No model result of any kind is used: only the damage labels of research/defects.py
(research/results/defect_labels.csv). Nothing has been scored on the locked test.

THE TEST RULE (version 1 written 2026-11-16 before the first selection; version 2 the same day,
after the user's check and still before anything was scored on it):

1. The unit is a real sign (track): its 30 photos always go together. Test signs never
   enter any fold or any training.
2. How many signs per class go to the test:
       Speed 20: 2 of 7 (the user's decision: today's test has only 1, and the folds need 5
                 left so that each of the 5 folds checks one Speed 20 sign)
       other classes: 20% of their signs, rounded -> Speed 30 15 of 74, No trucks 13 of 67,
                 Priority 9 of 44, Straight 8 of 40.  Total 47 signs = 1,410 photos.
3. A sign's damage profile = how many of its 30 photos carry each label: covered, glare,
   streaks, dark, washed, blurry, small, clean.
4. Within each class, the chosen signs must have, together, the damage mix closest to the
   whole class. Distance = sum over labels of weight x |share in the chosen signs' photos -
   share in all the class's photos|. Weights: 1, but 0.5 for streaks and blurry (their
   detectors are the least reliable, see research/results/defect_labels_check.md).
5. Coverage: every label carried by at least 20 photos of a class must appear on at least 2
   of that class's test photos.
6. Search: classes with at most 200,000 possible choices are searched exhaustively (Speed 20:
   21 choices). Larger classes: 64 local searches from seeded random starts (seeds 0-63),
   each swapping one chosen sign for one other while the distance drops; the best result
   wins. Ties go to the alphabetically first list of signs.
7. (version 2) Signs in FORCED_TEST are always in the test, at the user's request; the rest
   of their class is chosen by rules 4-6 around them.
       3_00028  the only sign seen at a strong angle: all 30 photos are about 2/3 as wide as
                tall (no other photo in the data is narrower than 0.75), dark and small.
                Cost: no angled sign is left for training.

THE FOLD RULE (written 2026-11-16 after the user approved the test, before any fold was used):

1. Folds use only the 185 signs outside the locked test, whole signs only.
2. 5 folds. Each class's signs are spread as evenly as possible (fold counts differ by at
   most 1); Speed 20: exactly 1 sign per fold.
3. Within that, each fold's damage mix per class should be close to the class's mix (less
   strict than the test): minimise the sum over classes and folds of
   (fold's share of the class's photos) x (damage-mix distance of rule 4).
4. Search: start from a seeded random even spread, then swap two signs of the same class
   between two folds while the total drops. One search per shuffle.
5. Three shuffles, seeds 0, 1 and 2, frozen as lists. A change must win on all three.
"""

import argparse
import csv
import itertools
import json
import math
import pathlib
import shutil

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
KINDS = ("covered", "glare", "streaks", "dark", "washed", "blurry", "small", "clean")
WEIGHTS = np.array([1, 1, 0.5, 1, 1, 0.5, 1, 1], float)
TEST_SIGNS = {0: 2}                 # Speed 20: user decision; other classes: round(20%)
TEST_SHARE = 0.2
FORCED_TEST = ("3_00028",)          # rule 7 (version 2): the one sign seen at a strong angle
RULE_VERSION = 2
EXHAUSTIVE_LIMIT = 200_000
RESTARTS = 64
MIN_PHOTOS_FOR_COVERAGE, MIN_TEST_PHOTOS = 20, 2
N_FOLDS, FOLD_SEEDS = 5, (0, 1, 2)
CLASS_NAMES = {0: "Speed 20", 1: "Speed 30", 2: "No trucks", 3: "Priority", 4: "Straight"}
SPLITS = HERE / "splits"


def sign_profiles(labels_csv):
    """{track: [class, counts per label over its photos, number of photos, file names]}"""
    signs = {}
    for r in csv.DictReader(open(labels_csv, encoding="utf-8")):
        t = r["track"]
        if t not in signs:
            signs[t] = [int(r["class"]), np.zeros(len(KINDS)), 0, []]
        signs[t][1] += [int(r[k]) for k in KINDS]
        signs[t][2] += 1
        signs[t][3].append(r["file_name"])
    return signs


def distance(counts, photos, target):
    return float(np.sum(WEIGHTS * np.abs(counts / photos - target)))


def covered_ok(counts, class_counts):
    need = class_counts >= MIN_PHOTOS_FOR_COVERAGE
    return bool(np.all(counts[need] >= MIN_TEST_PHOTOS))


# ----------------------------------------------------------------------------- the test
def choose(tracks, C, P, k, target, class_counts, forced=()):
    """Best k-subset of `tracks` (counts C, photos P) containing `forced`. Returns (subset, distance, search)."""
    n = len(tracks)
    fixed = [int(np.flatnonzero(tracks == t)[0]) for t in forced]
    free = [i for i in np.argsort(tracks) if i not in fixed]          # alphabetical tie-break
    m = k - len(fixed)

    def score(sel):
        sel = fixed + list(sel)
        c, p = C[sel].sum(0), P[sel].sum()
        return distance(c, p, target) + (0 if covered_ok(c, class_counts) else 1e3)

    def key(sel):
        return (round(score(sel), 12), sorted(tracks[fixed + list(sel)]))

    if math.comb(len(free), m) <= EXHAUSTIVE_LIMIT:
        best = min((list(s) for s in itertools.combinations(free, m)), key=key)
        how = "exhaustive"
    else:
        results = []
        for seed in range(RESTARTS):
            rng = np.random.default_rng(seed)
            sel = [int(i) for i in rng.choice(free, m, replace=False)]
            cur = score(sel)
            while True:
                move, val = None, cur
                for a in range(m):
                    for b in free:
                        if b in sel:
                            continue
                        trial = sel[:a] + [b] + sel[a + 1:]
                        v = score(trial)
                        if v < val - 1e-12:
                            move, val = trial, v
                if move is None:
                    break
                sel, cur = move, val
            results.append(sel)
        best = min(results, key=key)
        how = f"local search, {RESTARTS} starts"
    return sorted(tracks[fixed + best]), score(best), how


def choose_test(labels_csv):
    signs = sign_profiles(labels_csv)
    out = {"rule_version": RULE_VERSION, "forced": list(FORCED_TEST), "kinds": list(KINDS),
           "weights": WEIGHTS.tolist(), "classes": {}}
    for c in range(5):
        tracks = np.array(sorted(t for t, v in signs.items() if v[0] == c))
        C = np.stack([signs[t][1] for t in tracks])
        P = np.array([signs[t][2] for t in tracks])
        class_counts = C.sum(0)
        target = class_counts / P.sum()
        k = TEST_SIGNS.get(c, int(round(TEST_SHARE * len(tracks))))
        forced = [t for t in FORCED_TEST if t in set(tracks)]
        chosen, dist, how = choose(tracks, C, P, k, target, class_counts, forced)
        sel = np.isin(tracks, chosen)
        out["classes"][str(c)] = {
            "name": CLASS_NAMES[c], "signs_in_class": len(tracks), "test_signs": chosen, "forced": forced,
            "test_photos": int(P[sel].sum()), "distance": dist, "search": how,
            "share_whole_class": dict(zip(KINDS, np.round(target, 4).tolist())),
            "share_test": dict(zip(KINDS, np.round(C[sel].sum(0) / P[sel].sum(), 4).tolist())),
            "share_rest": dict(zip(KINDS, np.round(C[~sel].sum(0) / P[~sel].sum(), 4).tolist())),
        }
    out["test_tracks"] = sorted(t for v in out["classes"].values() for t in v["test_signs"])
    out["test_photos"] = sorted(f for t in out["test_tracks"] for f in signs[t][3])
    return out, signs


def extract(result, signs, data, dest, labels_csv):
    """Copy the test photos to dest/<class>/, plus one contact sheet per class (one row per
    sign, its 30 photos in order, with damage letters) and a short README."""
    import cv2
    dest = pathlib.Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    data = pathlib.Path(data)
    lab = {r["file_name"]: r for r in csv.DictReader(open(labels_csv, encoding="utf-8"))}
    letters = {"covered": "C", "glare": "G", "streaks": "S", "dark": "D", "washed": "W", "blurry": "B", "small": "s"}
    (dest / "sheets").mkdir(exist_ok=True)
    for c, v in result["classes"].items():
        (dest / c).mkdir(exist_ok=True)
        rows = []
        for t in v["test_signs"]:
            tiles = []
            for f in sorted(signs[t][3]):
                shutil.copy2(data / c / f, dest / c / f)
                im = cv2.imread(str(data / c / f))
                tile = np.full((84, 64, 3), 255, np.uint8)
                tile[:64] = cv2.resize(im, (64, 64), interpolation=cv2.INTER_CUBIC)
                tag = "".join(l for k, l in letters.items() if lab[f][k] == "1") or "-"
                cv2.putText(tile, tag, (2, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 200), 1)
                tiles.append(cv2.copyMakeBorder(tile, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            head = np.full((86, 90, 3), 255, np.uint8)
            cv2.putText(head, t, (2, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
            rows.append(np.hstack([head] + tiles))
        cv2.imwrite(str(dest / "sheets" / f"class_{c}_{v['name'].replace(' ', '_')}.png"), np.vstack(rows))
    lines = [f"# Locked test (rule version {result['rule_version']}, locked 2026-11-16)", "",
             "Chosen by the rule in `research/splits.py` from the damage labels in",
             "`research/results/defect_labels.csv`, approved by the user. Nothing has been scored on it.", "",
             f"**{len(result['test_tracks'])} real signs, {len(result['test_photos'])} photos.** "
             "Folders `0`-`4` hold the photos by class; `sheets/` shows each sign as one row of 30 photos "
             "with its damage letters (C covered, G glare, S streaks, D dark, W washed, B blurry, s small, - none).", "",
             "| Class | Signs in test | Photos | Signs left for folds |", "|---|---:|---:|---:|"]
    for c, v in result["classes"].items():
        lines.append(f"| {c} {v['name']} | {len(v['test_signs'])} of {v['signs_in_class']} | {v['test_photos']} | "
                     f"{v['signs_in_class'] - len(v['test_signs'])} |")
    lines += ["", "**Damage mix: share of photos with each label, test vs whole class**", "",
              "| Class | " + " | ".join(KINDS) + " |", "|---|" + "---:|" * len(KINDS)]
    for c, v in result["classes"].items():
        lines.append(f"| {c} test | " + " | ".join(f"{v['share_test'][k]:.0%}" for k in KINDS) + " |")
        lines.append(f"| {c} class | " + " | ".join(f"{v['share_whole_class'][k]:.0%}" for k in KINDS) + " |")
    lines += ["", "**Signs chosen** (forced by rule 7: " + ", ".join(result["forced"]) + ")", ""]
    lines += [f"- {v['name']}: " + ", ".join(v["test_signs"]) for v in result["classes"].values()]
    (dest / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- the folds
def make_folds(signs, test_tracks, seed):
    """One shuffle: {track: fold 1..5} for every sign outside the test (fold rule 2-4)."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    total = 0.0
    for c in range(5):
        tracks = np.array(sorted(t for t, v in signs.items() if v[0] == c and t not in test_tracks))
        C = np.stack([signs[t][1] for t in tracks])
        P = np.array([signs[t][2] for t in tracks], float)
        target = C.sum(0) / P.sum()
        assign = np.resize(np.arange(N_FOLDS), len(tracks))       # even spread: counts differ by <= 1
        rng.shuffle(assign)

        def cost(a):
            out = 0.0
            for f in range(N_FOLDS):
                m = a == f
                out += P[m].sum() / P.sum() * distance(C[m].sum(0), P[m].sum(), target)
            return out

        cur = cost(assign)
        while True:
            move, val = None, cur
            for i in range(len(tracks)):
                for j in range(i + 1, len(tracks)):
                    if assign[i] == assign[j]:
                        continue
                    trial = assign.copy()
                    trial[i], trial[j] = trial[j], trial[i]
                    v = cost(trial)
                    if v < val - 1e-12:
                        move, val = trial, v
            if move is None:
                break
            assign, cur = move, val
        total += cur
        fold_of.update({t: int(a) + 1 for t, a in zip(tracks, assign)})
    return fold_of, total


def folds_report(signs, fold_of):
    """Per fold: signs and photos per class, and the damage mix of all its photos."""
    rep = []
    for f in range(1, N_FOLDS + 1):
        ts = [t for t, k in fold_of.items() if k == f]
        C = np.sum([signs[t][1] for t in ts], axis=0)
        P = sum(signs[t][2] for t in ts)
        rep.append({"fold": f, "signs": len(ts), "photos": P,
                    "signs_per_class": {str(c): sum(signs[t][0] == c for t in ts) for c in range(5)},
                    "damage_share": dict(zip(KINDS, np.round(C / P, 4).tolist()))})
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["test", "folds"])
    ap.add_argument("--labels", default=str(HERE / "results" / "defect_labels.csv"))
    ap.add_argument("--data", default=str(HERE.parent.parent / "Training_Set"))
    ap.add_argument("--extract", default=None, help="folder to copy the test photos into, for checking by eye")
    args = ap.parse_args()
    SPLITS.mkdir(parents=True, exist_ok=True)
    if args.what == "test":
        result, signs = choose_test(args.labels)
        result["status"] = "locked 2026-11-16 after the user's check; nothing scored on it yet"
        (SPLITS / "locked_test.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        for c, v in result["classes"].items():
            print(f"{v['name']:10s} {len(v['test_signs']):2d} of {v['signs_in_class']:2d} signs, {v['test_photos']:4d} photos, "
                  f"distance {v['distance']:.4f} ({v['search']})")
        print(f"total {len(result['test_tracks'])} signs, {len(result['test_photos'])} photos -> {SPLITS / 'locked_test.json'}")
        if args.extract:
            extract(result, signs, args.data, args.extract, args.labels)
            print("photos and sheets copied to", args.extract)
        return
    signs = sign_profiles(args.labels)
    test = set(json.loads((SPLITS / "locked_test.json").read_text())["test_tracks"])
    out = {"rule": "fold rule in research/splits.py", "locked_test": "research/splits/locked_test.json", "shuffles": []}
    for seed in FOLD_SEEDS:
        fold_of, cost = make_folds(signs, test, seed)
        assert not set(fold_of) & test and len(fold_of) == len(signs) - len(test)
        out["shuffles"].append({"seed": seed, "cost": cost, "fold_of_track": dict(sorted(fold_of.items())),
                                "folds": folds_report(signs, fold_of)})
        sizes = [f["photos"] for f in out["shuffles"][-1]["folds"]]
        print(f"shuffle {seed}: cost {cost:.4f}, photos per fold {sizes}")
    same = lambda a, b: np.mean([(a[s] == a[t]) == (b[s] == b[t]) for s, t in itertools.combinations(sorted(a), 2)])
    fo = [s["fold_of_track"] for s in out["shuffles"]]
    print("pairs of signs treated alike (together or apart) by two shuffles:",
          ", ".join(f"{i}-{j} {same(fo[i], fo[j]):.0%}" for i, j in itertools.combinations(range(len(fo)), 2)))
    (SPLITS / "folds.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("->", SPLITS / "folds.json")


if __name__ == "__main__":
    main()
