"""
stack.py - votes between models and complete two-judge pipelines, built from the free-search results without refitting.

    py -3.13 -m Techniques.stack <specs.json>          (from Abdallah/)

Every number here is honest: a vote's weights and the judge-2 combiner are fitted ONLY on inner out-of-fold scores of
the training originals of the same outer training part (free.py mode "inner"), then applied to the held-out fold.

A vote spec:     {"kind": "vote", "task": "pair"|"s1", "members": [free jobs], "how": "stack"|"mean", "C": 0.1, "folds": ...}
  stack = standardised member scores -> L2 logistic regression (C); mean = each member calibrated by its own logistic
  regression, then the (weighted) average probability.
A pipeline spec: {"kind": "pipe", "j1": free job or vote spec (s1), "j2": [free jobs (pair)], "C": 1.0, "j1_input": true, "how": "stack"|"mean",
                  "folds": "tune"|"all"|"tests"}
  Judge 1 decides; photos it calls Speed 20 or 30 are re-decided by a logistic combiner of judge 1's 20-vs-30 score(s)
  and every judge-2 member's score (as in train.py). j2 = [] means judge 1 alone.
  Non-pair photos that judge 1 wrongly routes to the pair are wrong whatever judge 2 says; in CV they keep judge 1's
  20/30 choice (same mistake count; only the 20/30 split of those few mistakes may differ from a real run). In "tests"
  every photo has judge-2 scores, so the run is exact.
Results: results/stack/<hash>.json.
"""
import hashlib
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from exploration import common as E  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from Techniques import free  # noqa: E402

OUT = HERE / "results" / "stack"
OUT.mkdir(parents=True, exist_ok=True)
PAIR = E.PAIR


_CACHE = {}


def _load(path, what):
    if path not in _CACHE:
        if not free.jexists(path):
            raise FileNotFoundError(f"missing {what}: {path.name}")
        if len(_CACHE) > 40:
            _CACHE.clear()
        _CACHE[path] = free.jload(path)
    return _CACHE[path]


def outer(job, folds):
    return _load(free.OUT / f"{free.tag({**job, 'folds': folds})}.json", "outer result")


def inner(job, folds, n=3):
    return _load(free.INNER / f"{free.tag({**job, 'folds': folds})}_i{n}.json", "inner result")


def tests_res(job, n=3):
    return _load(free.TESTS / f"{free.tag({**job, 'folds': 'all'})}_i{n}.json", "tests result")


CAP = float(np.log((1 - 1e-4) / 1e-4))     # 9.21. Probability models (QDA, MLP) are wildly over-confident at full precision
# (log-odds of +-100s); uncapped, those extremes dominate every vote (measured: 3-member vote 50 -> 67 mistakes on 25 folds).
# Capping each member's confidence at 99.99% (what the earlier rounded probabilities did by accident) is kept deliberately.


def cols(scores, kind, task):
    """Member scores -> columns for a combiner: pair = one log-odds-like column (positive = Speed 30);
    s1 = log-probabilities or margins of the 5 classes.
    kinds: "logproba" (log p, current), "proba" (rounded p, older round-1 files), "margin", "margin+pair" (s1 SVM + OVO column)."""
    S = np.asarray(scores, np.float64)
    if task == "pair":
        if kind == "logproba":                 # confidence capped at 99.99% (log-odds +-9.21): see CAP
            return np.clip(S[:, 1] - S[:, 0], -CAP, CAP)[:, None]
        if kind == "proba":
            p = np.clip(S[:, 1], 1e-4, 1 - 1e-4)
            return np.log(p / (1 - p))[:, None]
        return S[:, :1]
    if kind == "proba":
        return np.log(np.clip(S, 1e-4, 1))
    if kind == "logproba":
        return np.maximum(S[:, :5], -CAP)
    return S[:, :5]


def pair_diff(scores, kind):
    """Judge 1's own 20-vs-30 opinion (positive = Speed 30). For the RBF SVM: its two-class Speed 20 vs 30 machine
    (as the shipped pipeline); otherwise the difference of the two classes' (log-probability) scores."""
    if kind == "margin+pair":
        return -np.asarray(scores, np.float64)[:, 5:6]
    S = cols(scores, kind, "s1")
    return (S[:, PAIR[1]] - S[:, PAIR[0]])[:, None]


def align(photos, values, want):
    pos = {p: i for i, p in enumerate(photos)}
    return np.asarray(values)[[pos[p] for p in want]]


class Stacker:
    def __init__(self, how="stack", C=0.1, weights=None):
        self.how, self.C, self.weights = how, C, weights

    def fit(self, blocks, y):
        if self.how == "stack":
            X = np.hstack(blocks)
            self.sc = StandardScaler().fit(X)
            self.m = LogisticRegression(C=self.C, max_iter=5000).fit(self.sc.transform(X), y)
        else:
            self.sc = [StandardScaler().fit(b) for b in blocks]
            self.m = [LogisticRegression(C=1.0, max_iter=5000).fit(s.transform(b), y) for s, b in zip(self.sc, blocks)]
        return self

    def proba(self, blocks):
        if self.how == "stack":
            return self.m.predict_proba(self.sc.transform(np.hstack(blocks)))
        w = np.asarray(self.weights or [1] * len(blocks), float)
        P = sum(wi * m.predict_proba(s.transform(b)) for wi, m, s, b in zip(w, self.m, self.sc, blocks))
        return P / w.sum()

    def classes(self):
        return (self.m if self.how == "stack" else self.m[0]).classes_


def tag(spec):
    return hashlib.md5(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- per-fold building blocks
def vote_fold(spec, key, y, test=False):
    """A vote's (held-out photos, scores, pred) for one outer fold, its stacker fitted on the inner scores.
    test=True: key is a split id and 'held-out' = the split's test photos + outside sets."""
    task = spec["task"]
    blocks_in, blocks_out, ref, ref_out, ophotos = [], [], None, None, None
    for m in spec["members"]:
        if test:
            T = tests_res(m)["splits"][key]
            kind = tests_res(m)["score_kind"]
            ip, isc = T["inner"]["photos"], T["inner"]["scores"]
            osc = {s: T[s]["scores"] for s in ("test", "outside_clean", "outside_damaged")}
        else:
            o, i = outer(m, spec["folds"]), inner(m, spec["folds"])
            kind = o["score_kind"]
            ip, isc = i["splits"][key]["photos"], i["splits"][key]["scores"]
            osc = {"cv": o["splits"][key]["scores"]}
            assert ref_out is None or ref_out == o["splits"][key]["photos"], "members score held-out photos in different orders"
            ophotos = ref_out = o["splits"][key]["photos"]
        ref = ref or ip
        blocks_in.append(cols(align(ip, isc, ref), kind, task))
        blocks_out.append({s: cols(v, kind, task) for s, v in osc.items()})
    st = Stacker(spec.get("how", "stack"), spec.get("C", 0.1), spec.get("weights")).fit(blocks_in, y[ref])
    res = {}
    for s in blocks_out[0]:
        P = st.proba([b[s] for b in blocks_out])
        res[s] = (P, st.classes()[P.argmax(1)])
    return res, (None if test else ophotos)


def j1_fold(j1, key, folds, test=False):
    """Judge 1 for one outer fold: held-out scores/preds, its 20-vs-30 opinion columns (held-out and inner)."""
    members = j1["members"] if j1.get("kind") == "vote" else [j1]
    if j1.get("kind") == "vote":
        _, y, _, _ = E.photos()
        vres, ophotos = vote_fold({**j1, "folds": folds}, key, y, test)
        preds = {s: v[1] for s, v in vres.items()}
    else:
        if test:
            T = tests_res(j1)["splits"][key]
            preds = {s: np.asarray(T[s]["pred"]) for s in ("test", "outside_clean", "outside_damaged")}
            ophotos = None
        else:
            o = outer(j1, folds)
            preds, ophotos = {"cv": np.asarray(o["splits"][key]["pred"])}, o["splits"][key]["photos"]
    ins, outs = [], []
    for m in members:
        if test:
            R = tests_res(m)
            T = R["splits"][key]
            ins.append((T["inner"]["photos"], pair_diff(T["inner"]["scores"], R["score_kind"])))
            outs.append({s: pair_diff(T[s]["scores"], R["score_kind"]) for s in ("test", "outside_clean", "outside_damaged")})
        else:
            o, i = outer(m, folds), inner(m, folds)
            ins.append((i["splits"][key]["photos"], pair_diff(i["splits"][key]["scores"], o["score_kind"])))
            outs.append({"cv": pair_diff(o["splits"][key]["scores"], o["score_kind"])})
    return preds, ophotos, ins, outs


def pipe_fold(spec, key, y, test=False):
    """Final answers of a two-judge pipeline for one outer fold (CV) or one split (tests)."""
    folds = spec["folds"] if not test else "all"
    preds, ophotos, j1_in, j1_out = j1_fold(spec["j1"], key, folds, test)
    j2 = spec.get("j2", [])
    if not j2:
        return preds, ophotos
    # inner rows for the combiner = true 20/30 training originals (the pair members' inner photos)
    m0 = tests_res(j2[0])["splits"][key]["inner"]["photos"] if test else inner(j2[0], folds)["splits"][key]["photos"]
    ref = list(m0)
    blocks_in, blocks_out = [], []
    if spec.get("j1_input", True):
        for (ip, v), o in zip(j1_in, j1_out):
            blocks_in.append(align(ip, v, ref)); blocks_out.append(o)
    for m in j2:
        if test:
            R = tests_res(m)
            T = R["splits"][key]
            blocks_in.append(cols(align(T["inner"]["photos"], T["inner"]["scores"], ref), R["score_kind"], "pair"))
            blocks_out.append({s: cols(T[s]["scores"], R["score_kind"], "pair") for s in ("test", "outside_clean", "outside_damaged")})
        else:
            o, i = outer(m, folds), inner(m, folds)
            blocks_in.append(cols(align(i["splits"][key]["photos"], i["splits"][key]["scores"], ref), o["score_kind"], "pair"))
            # pair members score only true 20/30 photos: place them at their positions among judge 1's held-out photos
            full = np.full((len(ophotos), 1), np.nan)
            pos = {p: j for j, p in enumerate(ophotos)}
            full[[pos[p] for p in o["splits"][key]["photos"]], :] = cols(o["splits"][key]["scores"], o["score_kind"], "pair")
            blocks_out.append({"cv": full})
    how = spec.get("how", "stack")                         # stack = one logistic over all inputs; mean = average of calibrated inputs
    comb = Stacker(how, spec.get("C", 1.0), spec.get("weights")).fit(blocks_in, (y[ref] == PAIR[1]).astype(int))
    final = {}
    for s, p1 in preds.items():
        p = np.array(p1)
        B = [b[s] for b in blocks_out]
        r = np.isin(p, PAIR) & ~np.isnan(np.hstack(B)).any(1)
        if r.any():
            is30 = comb.proba([b[r] for b in B])[:, 1] > 0.5
            p[r] = np.where(is30, PAIR[1], PAIR[0])
        final[s] = p
    return final, ophotos


def fold_keys(folds):
    sp = E.split_by_id(free.SPLITS)
    return [f"{sid}/{k}" for sid in sp for k in ([1] if folds == "tune" else [1, 2, 3, 4, 5])]


def summarise(y, per_key):
    """per_key: {key: (photos, pred)} -> totals per split and overall."""
    res = {"splits": {}, "errors": 0, "outside_pair": 0}
    by_split = {}
    for key, (ph, pr) in per_key.items():
        ph, pr = np.asarray(ph), np.asarray(pr)
        yt = y[ph]
        wrong = pr != yt
        swap = np.isin(yt, PAIR) & np.isin(pr, PAIR)
        res["splits"][key] = {"photos": ph.tolist(), "pred": pr.tolist(), "errors": int(wrong.sum()),
                              "outside_pair": int((wrong & ~swap).sum()),
                              "20->30": int(np.sum((yt == PAIR[0]) & (pr == PAIR[1]))),
                              "30->20": int(np.sum((yt == PAIR[1]) & (pr == PAIR[0])))}
        res["errors"] += int(wrong.sum())
        res["outside_pair"] += int((wrong & ~swap).sum())
        sid = key.split("/")[0]
        by_split.setdefault(sid, ([], []))
        by_split[sid][0].extend(yt.tolist()); by_split[sid][1].extend(pr.tolist())
    res["macro_f1_per_split"] = {s: float(f1_score(a, b, average="macro")) for s, (a, b) in by_split.items()}
    res["mistakes_per_split"] = {s: int(np.sum(np.array(a) != np.array(b))) for s, (a, b) in by_split.items()}
    for d in ("20->30", "30->20"):
        res[d] = sum(v[d] for v in res["splits"].values())
    return res


def run(spec):
    out = OUT / f"{tag(spec)}.json"
    if free.jexists(out):
        return free.jload(out)
    t0 = time.time()
    _, y, groups, _ = E.photos()
    if spec.get("folds") == "tests":
        res = run_tests(spec, y, groups)
    else:
        per = {}
        for key in fold_keys(spec["folds"]):
            if spec["kind"] == "vote":
                v, ph = vote_fold(spec, key, y)
                per[key] = (ph, v["cv"][1])
            else:
                f, ph = pipe_fold(spec, key, y)
                per[key] = (ph, f["cv"])
        res = summarise(y, per)
    res = {"spec": spec, **res, "seconds": time.time() - t0}
    free.jsave(out, res)
    E.log(f"{spec['kind']} {spec.get('name', '')} [{spec['folds']}]: errors {res.get('errors')}, "
          f"outside pair {res.get('outside_pair')}, 20->30 {res.get('20->30')}, 30->20 {res.get('30->20')}")
    return res


def run_tests(spec, y, groups):
    from comparison import common as C
    oy = {k: C.outside_files(k)[1] for k in ("clean", "damaged")}
    res = {"tests": {}}
    for sid, sp in E.split_by_id(free.SPLITS).items():
        te = np.flatnonzero(E.fold_of_photo(sp, groups) == 0)
        if spec["kind"] == "vote":
            v, _ = vote_fold(spec, sid, y, test=True)
            f = {s: v[s][1] for s in v}
        else:
            f, _ = pipe_fold(spec, sid, y, test=True)
        r = {"test_photos": te.tolist(), "test_pred": np.asarray(f["test"]).tolist(),
             "test_errors": int(np.sum(np.asarray(f["test"]) != y[te])),
             "test_macro_f1": float(f1_score(y[te], f["test"], average="macro"))}
        for k in ("clean", "damaged"):
            r[f"outside_{k}"] = np.asarray(f[f"outside_{k}"]).tolist()
            r[f"outside_{k}_acc"] = float(np.mean(np.asarray(f[f"outside_{k}"]) == oy[k]))
            r[f"outside_{k}_macro_f1"] = float(f1_score(oy[k], f[f"outside_{k}"], average="macro"))
        res["tests"][sid] = r
        E.log(f"[{sid}] test {r['test_errors']} wrong, outside clean {r['outside_clean_acc']:.4f}, damaged {r['outside_damaged_acc']:.4f}")
    return res


def main():
    specs = json.loads(pathlib.Path(sys.argv[1]).read_text())
    for s in specs:
        try:
            run(s)
        except FileNotFoundError as e:
            E.log(f"SKIPPED {s.get('name', '')}: {e}")


if __name__ == "__main__":
    main()
