"""
locate_newfolds.py - does the sign-locating fix (research/locate.py) help corner signs without
breaking normal photos? 3 frozen new-fold shuffles; the locked test is not used.

    py -3.13 -m research.locate_newfolds --data ../Training_Set          (from Abdallah/)

Model per fold = today's recipe (baseline_newfolds.py; corner copies were not adopted).
The fix: if Judge 1 + referee answer Speed 20 or 30 AND the locator's gate fires, the photo is
re-centred on the found ring and classified again by the same model.

Each checked photo is scored in these forms:
    normal            the photo as it is: plain model vs model + fix (any newly broken photo counts)
    corner, plain     one corner copy per photo (sign scaled 0.5-0.7, pushed into a corner, empty
                      area filled; fills cycle replicate / mirror / blur / constant), plain model
    corner, oracle    the same copy cropped at the TRUE sign position (upper bound: shows whether
                      finding the sign is enough, or the shrunk digits are simply too small)
    corner, fix       the same copy with the real fix (locator + gate)
Writes research/results/newfolds_locate.json and .md (the .json uses the normal+fix answers
so research/metrics_table.py can list it).
"""
import argparse
import json
import pathlib
import time

import numpy as np
from joblib import Parallel, delayed

import train as T
from pipeline.data import load_training_set
from pipeline.features import digit_features, stage1_features
from pipeline.training import extract
from research import locate as L
from research import offcentre as O

HERE = pathlib.Path(__file__).resolve().parent
FILLS = ("replicate", "mirror", "blur", "constant")
SEED = 4242


def corner_copy(img, i):
    rng = np.random.default_rng([SEED, i])
    s, corner, inset = rng.uniform(*O.EXTREME_SCALE), O.CORNERS[int(rng.integers(4))], rng.uniform(*O.EXTREME_INSET)
    sx, sy = (-1 if "left" in corner else 1), (-1 if "top" in corner else 1)
    dx, dy = sx * ((1 - s) / 2 - inset), sy * ((1 - s) / 2 - inset)
    placed = O.place(img, s, dx, dy, FILLS[i % len(FILLS)])
    return placed, L.oracle_recentre(placed, s, dx, dy)


def feats(images):
    return extract(images, stage1_features), extract(images, digit_features)


def summary(y, pred):
    m = T.metrics(y, pred)
    return {"accuracy": m["accuracy"], "weighted_f1": m["weighted_f1"], "macro_f1": m["macro_f1"],
            "errors": m["errors"], "speed20_recall": float(np.mean(pred[y == 0] == 0)),
            "confusion_matrix": m["confusion_matrix"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    t0 = time.time()
    folds = json.loads((HERE / "splits" / "folds.json").read_text())
    test = set(json.loads((HERE / "splits" / "locked_test.json").read_text())["test_tracks"])
    images, y, groups, names = load_training_set(args.data)
    keep = np.flatnonzero(~np.isin(groups, list(test)))
    imgs, yy, gg = [images[i] for i in keep], y[keep], groups[keep]
    del images

    # everything the model does not influence is computed once
    X1, X2, Y, G = T.training_rows(imgs, yy, gg)
    cc = Parallel(n_jobs=8, backend="threading")(delayed(corner_copy)(im, int(i)) for i, im in zip(keep, imgs))
    corner, oracle = [c[0] for c in cc], [c[1] for c in cc]
    loc_n = Parallel(n_jobs=8, backend="threading")(delayed(L.locate)(im) for im in imgs)
    loc_c = Parallel(n_jobs=8, backend="threading")(delayed(L.locate)(im) for im in corner)
    fire_n = np.array([d["fire"] for d in loc_n]); fire_c = np.array([d["fire"] for d in loc_c])
    re_n = [L.recentre(imgs[i], loc_n[i]["cx"], loc_n[i]["cy"], loc_n[i]["r"]) for i in np.flatnonzero(fire_n)]
    re_c = [L.recentre(corner[i], loc_c[i]["cx"], loc_c[i]["cy"], loc_c[i]["r"]) for i in np.flatnonzero(fire_c)]
    F = {"corner": feats(corner), "oracle": feats(oracle),
         "re_n": feats(re_n) if re_n else None, "re_c": feats(re_c) if re_c else None}
    pos_n = np.full(len(imgs), -1); pos_n[np.flatnonzero(fire_n)] = np.arange(fire_n.sum())
    pos_c = np.full(len(imgs), -1); pos_c[np.flatnonzero(fire_c)] = np.arange(fire_c.sum())
    print(f"{len(imgs)} photos; gate fires on {fire_n.sum()} normal and {fire_c.sum()} corner photos "
          f"({time.time() - t0:.0f}s)", flush=True)

    report = {"gate": {"normal_fires": int(fire_n.sum()), "corner_fires": int(fire_c.sum()), "photos": len(imgs),
                       "normal_fires_by_class": {c: int(fire_n[yy == c].sum()) for c in range(5)},
                       "corner_fires_by_class": {c: int(fire_c[yy == c].sum()) for c in range(5)}},
              "shuffles": []}
    for sh in folds["shuffles"]:
        fold_of = np.array([sh["fold_of_track"][t] for t in gg])
        P = {k: np.empty_like(yy) for k in ("normal", "normal_fix", "normal_fixB", "normal_fixC", "corner", "oracle", "corner_fix", "corner_fixB", "corner_fixC")}
        for f in range(1, 6):
            val = fold_of == f
            rows = np.isin(G, list(set(gg[~val])))
            clf = T.fit_model(X1[rows], X2[rows], Y[rows], G[rows], yy[~val], gg[~val])
            v = np.flatnonzero(val)
            P["normal"][v] = clf.predict_features(X1[v], X2[v])
            for key, Fk in (("corner", F["corner"]), ("oracle", F["oracle"])):
                P[key][v] = clf.predict_features(Fk[0][v], Fk[1][v])
            for base, fire, pos, R in (("normal", fire_n, pos_n, F["re_n"]), ("corner", fire_c, pos_c, F["re_c"])):
                for rule in ("fix", "fixB", "fixC"):
                    P[f"{base}_{rule}"][v] = P[base][v]
                act = v[fire[v]]
                if len(act):
                    re = clf.predict_features(R[0][pos[act]], R[1][pos[act]])
                    a = np.isin(P[base][act], (0, 1))                   # rule A: plain answer is 20 / 30
                    P[f"{base}_fix"][act[a]] = re[a]
                    b = np.isin(re, (0, 1))                             # rule B: re-centred answer is 20 / 30
                    P[f"{base}_fixB"][act[b]] = re[b]
                    P[f"{base}_fixC"][act] = re                         # rule C: always the re-centred answer
            print(f"shuffle {sh['seed']} fold {f} ({time.time() - t0:.0f}s)", flush=True)
        s = {k: summary(yy, p) for k, p in P.items()}
        for rule in ("fix", "fixB", "fixC"):
            s[f"newly_broken_{rule}"] = int(np.sum((P["normal"] == yy) & (P[f"normal_{rule}"] != yy)))
            s[f"newly_fixed_{rule}"] = int(np.sum((P["normal"] != yy) & (P[f"normal_{rule}"] == yy)))
        s["seed"] = sh["seed"]
        s["confusion_matrix"] = s["normal_fixB"]["confusion_matrix"]
        report["shuffles"].append(s)
        for rule in ("fix", "fixB", "fixC"):
            print(f"shuffle {sh['seed']} rule {rule}: normal {s['normal']['errors']} -> {s['normal_' + rule]['errors']} "
                  f"(broken {s['newly_broken_' + rule]}, fixed {s['newly_fixed_' + rule]}); corner acc "
                  f"{s['corner']['accuracy']:.3f} -> {s['corner_' + rule]['accuracy']:.3f} (true position "
                  f"{s['oracle']['accuracy']:.3f}); corner Speed 20 {s['corner']['speed20_recall']:.2f} -> "
                  f"{s['corner_' + rule]['speed20_recall']:.2f}", flush=True)
    out = HERE / "results" / "newfolds_locate.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    md = ["# Sign-locating fix on the new folds", "",
          f"Gate fires on {report['gate']['normal_fires']} normal photos and {report['gate']['corner_fires']} "
          f"corner copies (of {len(imgs)}). The fix acts only when the answer is Speed 20 or 30.", "",
          "| Shuffle | Form | Accuracy | Weighted F1 | Macro F1 | Mistakes | Speed 20 recall |", "|---|---|---:|---:|---:|---:|---:|"]
    for s in report["shuffles"]:
        for k, label in (("normal", "normal, plain"), ("normal_fix", "normal, fix A (plain answer 20/30)"),
                         ("normal_fixB", "normal, fix B (re-centred answer 20/30)"), ("normal_fixC", "normal, fix C (always)"),
                         ("corner", "corner, plain"), ("oracle", "corner, true position"),
                         ("corner_fix", "corner, fix A"), ("corner_fixB", "corner, fix B"), ("corner_fixC", "corner, fix C")):
            r = s[k]
            md.append(f"| {s['seed']} | {label} | {r['accuracy']:.2%} | {r['weighted_f1']:.4f} | {r['macro_f1']:.4f} | "
                      f"{r['errors']} | {r['speed20_recall']:.1%} |")
        for rule in ("fix", "fixB", "fixC"):
            md.append(f"| {s['seed']} | normal photos newly broken / fixed, {rule} | | | | {s['newly_broken_' + rule]} / "
                      f"{s['newly_fixed_' + rule]} | |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
