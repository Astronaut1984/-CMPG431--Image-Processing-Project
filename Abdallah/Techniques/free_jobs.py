"""
free_jobs.py - write the job lists of the free model search, round by round.

    py -3.13 -m Techniques.free_jobs r1          (from Abdallah/) -> Techniques/free/jobs_r1_pair.json, jobs_r1_s1.json

Round 1 = the Codex design (codex/free_r0_answer.md), <= 12 settings per family and judge, tuned on 5 folds.
Deviations from that design, made only for run time, are marked DEV and were sent to Codex for critique:
  DEV1 trees / boosting on the 4,544-number set R use policy O (originals only): with all copies one HGB fit takes ~25 min.
  DEV2 random forest / extra trees on R use max_features {sqrt, 0.05 / 0.15} instead of {sqrt, 0.3 / 0.5} (same reason).
  DEV3 chi2 on R uses policy O (the 3x expanded map of 30k rows would not fit in free memory).
  DEV4 the shipped SVM setting is added to each judge as a reference row (balanced class weights).
"""
import itertools
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "free"
OUT.mkdir(exist_ok=True)

Z, SP = ["std"], lambda k: ["std", f"pca:{k}", "std"]
P = lambda k: ["std", f"pca:{k}"]
W = lambda k: ["std", f"pcaw:{k}"]
L2P = lambda k: ["std", f"pca:{k}", "l2"]
LDAE = lambda k: ["std", f"pca:{k}", "lda"]


def J(task, fs, family, prep, policy, **params):
    return {"task": task, "fs": fs, "family": family, "prep": prep, "policy": policy, "params": params, "folds": "tune"}


def r1_s1():
    j = []
    for (fs, pr), C in itertools.product([("hog", Z), ("hog", SP(384)), ("U", Z)], (0.001, 0.01, 0.1, 1)):
        j.append(J("s1", fs, "logreg", pr, "A", C=C, class_weight=None))
    for fs, C, cw in itertools.product(("hog", "U"), (0.001, 0.01, 0.1), (None, "balanced")):
        j.append(J("s1", fs, "linsvm", Z, "A", C=C, class_weight=cw))
    for fs, C, g in itertools.product(("hog", "U"), (1, 10, 100), (0.3, 1)):
        j.append(J("s1", fs, "svm", P(192), "A", C=C, gmult=g, class_weight=None))
    j.append(J("s1", "hog", "svm", P(192), "A", C=10, gmult=1, class_weight="balanced"))          # DEV4 shipped judge 1
    for pr, k, w in itertools.product([W(32), L2P(64), LDAE(192)], (3, 15), ("uniform", "distance")):
        j.append(J("s1", "hog", "knn", pr, "O", k=k, weights=w))
    for k, sh, pri in itertools.product((64, 192, 384), ("auto", 0.3), ("orig", "equal")):
        j.append(J("s1", "hog", "lda", P(k), "B", shrinkage=sh, priors=pri))
    for k, reg, pri in itertools.product((16, 32, 64), (0.5, 0.9), ("orig", "equal")):
        j.append(J("s1", "hog", "qda", P(k), "B", reg=reg, priors=pri))
    for k, vs in itertools.product((16, 32, 64), (0.001, 0.01, 0.1, 1)):
        j.append(J("s1", "hog", "gnb", SP(k), "B", var_smoothing=vs, priors="orig"))
    for fs, leaf in itertools.product(("hog", "T", "Tp"), (1, 4)):
        for mf in (("sqrt", 0.05) if fs == "hog" else ("sqrt", 0.3)):                            # DEV2
            j.append(J("s1", fs, "rf", [], "O" if fs == "hog" else "A", n=300, max_features=mf, leaf=leaf, class_weight=None))   # DEV1
    for fs, leaf in itertools.product(("hog", "T", "Tp"), (1, 4)):
        for mf in (("sqrt", 0.15) if fs == "hog" else ("sqrt", 0.5)):                            # DEV2
            j.append(J("s1", fs, "et", [], "O" if fs == "hog" else "A", n=400, max_features=mf, leaf=leaf, bootstrap=False, class_weight=None))
    for fs, (lv, l2), it in itertools.product(("hog", "T", "Tp"), ((15, 1), (31, 10)), (150, 300)):
        j.append(J("s1", fs, "hgb", [], "O" if fs == "hog" else "A", lr=0.08, bins=63, min_leaf=20, leaves=lv, l2=l2, iters=it, class_weight=None))
    for fs, d, l2 in itertools.product(("hog", "T", "Tp"), (4, 6), (3, 15)):
        j.append(J("s1", fs, "cat", [], "O" if fs == "hog" else "A", iters=600, lr=0.07, depth=d, l2=l2, borders=64, subsample=0.8, weights=None))
    for fs, h, a in itertools.product(("hog", "U"), (64, 128), (0.1, 1, 10)):
        j.append(J("s1", fs, "mlp", SP(128), "A", hidden=[h], alpha=a))
    for fs, st, C in itertools.product(("hog", "U"), (1, 2), (0.01, 0.1, 1)):
        j.append(J("s1", fs, "linsvm", [f"l1blocks:{fs}", f"chi2:{st}"], "O" if fs == "hog" else "A", C=C, class_weight=None))   # DEV3
    return j


def r1_pair():
    j = []
    for pr, C in itertools.product([Z, SP(64), SP(128)], (0.003, 0.03, 0.3, 3)):
        j.append(J("pair", "D", "logreg", pr, "A", C=C, class_weight=None))
    for pr, C, cw in itertools.product([Z, SP(128)], (0.01, 0.1, 1), (None, "balanced")):
        j.append(J("pair", "D", "linsvm", pr, "A", C=C, class_weight=cw))
    for k, C, g in itertools.product((64, 128), (1, 10, 100), (0.3, 1)):
        j.append(J("pair", "D", "svm", P(k), "A", C=C, gmult=g, class_weight=None))
    j.append(J("pair", "D", "svm", P(192), "A", C=10, gmult=2, class_weight="balanced"))       # DEV4 winner F's specialist
    j.append(J("pair", "digit", "svm", P(192), "A", C=10, gmult=1, class_weight="balanced"))   # DEV4 shipped specialist
    for pr, k, w in itertools.product([W(16), L2P(32), LDAE(64)], (3, 15), ("uniform", "distance")):
        j.append(J("pair", "D", "knn", pr, "O", k=k, weights=w))
    for k, sh, pri in itertools.product((16, 32, 64), ("auto", 0.3), ("orig", "equal")):
        j.append(J("pair", "D", "lda", P(k), "B", shrinkage=sh, priors=pri))
    for k, reg, pri in itertools.product((8, 16, 32), (0.5, 0.9), ("orig", "equal")):
        j.append(J("pair", "D", "qda", P(k), "B", reg=reg, priors=pri))
    for k, vs in itertools.product((8, 16, 32), (0.001, 0.01, 0.1, 1)):
        j.append(J("pair", "D", "gnb", SP(k), "B", var_smoothing=vs, priors="orig"))
    for fs, mf, leaf in itertools.product(("D", "Q"), ("sqrt", 0.5), (1, 3, 8)):
        j.append(J("pair", fs, "rf", [], "A", n=300, max_features=(0.2 if fs == "D" and mf == 0.5 else mf), leaf=leaf, class_weight=None))   # DEV2
    for fs, mf, leaf in itertools.product(("D", "Q"), ("sqrt", 0.5), (1, 3, 8)):
        j.append(J("pair", fs, "et", [], "A", n=400, max_features=(0.2 if fs == "D" and mf == 0.5 else mf), leaf=leaf, bootstrap=False, class_weight=None))
    for fs, (lv, l2), it in itertools.product(("D", "Q"), ((7, 1), (15, 1), (15, 10)), (150, 300)):
        j.append(J("pair", fs, "hgb", [], "A", lr=0.08, bins=63, min_leaf=20, leaves=lv, l2=l2, iters=it, class_weight=None))
    for fs, d, l2 in itertools.product(("D", "Q"), (3, 5, 7), (3, 15)):
        j.append(J("pair", fs, "cat", [], "A", iters=600, lr=0.07, depth=d, l2=l2, borders=64, subsample=0.8, weights=None))
    for k, h, a in itertools.product((32, 64), (32, 64), (0.1, 1, 10)):
        j.append(J("pair", "D", "mlp", SP(k), "A", hidden=[h], alpha=a))
    for fs, st, C in itertools.product(("lefthog", "lefthog+lbpleft"), (1, 2), (0.01, 0.1, 1)):
        j.append(J("pair", fs, "linsvm", [f"l1blocks:{fs}", f"chi2:{st}"], "A", C=C, class_weight=None))
    return j


SP3 = lambda k: ["std", f"pca:{k}", "std"]


def pair_best():
    """Round-1 best two per family kept by the Codex critique (codex/free_r1_pair_answer.md)."""
    J_ = lambda *a, **k: J("pair", *a, **k)
    return {
        "qda": [J_("D", "qda", P(32), "B", reg=0.5, priors="orig"), J_("D", "qda", P(32), "B", reg=0.9, priors="equal")],
        "mlp": [J_("D", "mlp", SP3(32), "A", hidden=[64], alpha=1), J_("D", "mlp", SP3(32), "A", hidden=[32], alpha=1)],
        "svm": [J_("D", "svm", P(64), "A", C=1, gmult=1, class_weight=None),
                J_("D", "svm", P(192), "A", C=10, gmult=2, class_weight="balanced")],          # 2nd = winner F's specialist
        "hgb": [J_("D", "hgb", [], "A", lr=0.08, bins=63, min_leaf=20, leaves=15, l2=10, iters=300, class_weight=None),
                J_("D", "hgb", [], "A", lr=0.08, bins=63, min_leaf=20, leaves=15, l2=1, iters=300, class_weight=None)],
        "logreg": [J_("D", "logreg", SP3(64), "A", C=3, class_weight=None), J_("D", "logreg", SP3(64), "A", C=0.3, class_weight=None)],
        "et": [J_("Q", "et", [], "A", n=400, max_features="sqrt", leaf=3, bootstrap=False, class_weight=None)],
    }


def r2_pair():
    """Codex round-2 grids for judge 2 (<= 8 per family; feature probes replace grid settings)."""
    j = []
    J_ = lambda *a, **k: J("pair", *a, **k)
    # QDA: P{32,48,64} x reg{0.3,0.5} orig + SP32/reg0.5 + probe lefthog+anchor
    for k, reg in itertools.product((32, 48, 64), (0.3, 0.5)):
        j.append(J_("D", "qda", P(k), "B", reg=reg, priors="orig"))
    j.append(J_("D", "qda", SP3(32), "B", reg=0.5, priors="orig"))
    j.append(J_("lefthog+anchor", "qda", P(32), "B", reg=0.5, priors="orig"))
    # MLP: SP32/A hidden{32,64} x alpha{0.3,1,3} (minus 32/0.3) + B/64/alpha{1,3} + probe
    for h, a in itertools.product((32, 64), (0.3, 1, 3)):
        if (h, a) != (32, 0.3):
            j.append(J_("D", "mlp", SP3(32), "A", hidden=[h], alpha=a))
    for a in (1, 3):
        j.append(J_("D", "mlp", SP3(32), "B", hidden=[64], alpha=a))
    j.append(J_("lefthog+anchor", "mlp", SP3(32), "A", hidden=[64], alpha=1))
    # SVM: P64/A C{0.3,1,3} x gmult{0.3,1} (minus 3/0.3 and 0.3/0.3) + B/C1/gmult{0.3,1} + 2 probes
    for C, g in itertools.product((0.3, 1, 3), (0.3, 1)):
        if (C, g) not in ((3, 0.3), (0.3, 0.3)):
            j.append(J_("D", "svm", P(64), "A", C=C, gmult=g, class_weight=None))
    for g in (0.3, 1):
        j.append(J_("D", "svm", P(64), "B", C=1, gmult=g, class_weight=None))
    for fs in ("lefthog+anchor", "dsift+struct"):
        j.append(J_(fs, "svm", P(64), "A", C=1, gmult=1, class_weight=None))
    # HGB: D raw policy{A,B} x iters{300,500} x l2{1,10}, leaves 15 (B/500/l2=1 replaced by the Q+lbpleft probe)
    for pol, it, l2 in itertools.product("AB", (300, 500), (1, 10)):
        if (pol, it, l2) != ("B", 500, 1):
            j.append(J_("D", "hgb", [], pol, lr=0.08, bins=63, min_leaf=20, leaves=15, l2=l2, iters=it, class_weight=None))
    j.append(J_("Q+lbpleft", "hgb", [], "A", lr=0.08, bins=63, min_leaf=20, leaves=15, l2=10, iters=300, class_weight=None))
    # logistic: SP{48,64} x C{1,3,10} (A) + SP64/B/C{1,3}
    for k, C in itertools.product((48, 64), (1, 3, 10)):
        j.append(J_("D", "logreg", SP3(k), "A", C=C, class_weight=None))
    for C in (1, 3):
        j.append(J_("D", "logreg", SP3(64), "B", C=C, class_weight=None))
    # MDA: SP{32,48} x reg{0.03,0.1,0.3,1}, k=2, B, orig priors
    for k, reg in itertools.product((32, 48), (0.03, 0.1, 0.3, 1)):
        j.append(J_("D", "mda", SP3(k), "B", k=2, reg=reg, priors="orig"))
    # CatBoost: A Q depth{2,3} x L2{15,40}; A D depth3 L2{15,40}; B Q and B D depth3 L2 15
    cat = dict(iters=600, lr=0.07, borders=64, subsample=0.8, weights=None)
    for d, l2 in itertools.product((2, 3), (15, 40)):
        j.append(J_("Q", "cat", [], "A", depth=d, l2=l2, **cat))
    for l2 in (15, 40):
        j.append(J_("D", "cat", [], "A", depth=3, l2=l2, **cat))
    for fs in ("Q", "D"):
        j.append(J_(fs, "cat", [], "B", depth=3, l2=15, **cat))
    # Extra trees: Q policy{A,B} x leaf{1,3,5,8} (B/8 replaced by the Q+lbpleft probe)
    for pol, leaf in itertools.product("AB", (1, 3, 5, 8)):
        if (pol, leaf) != ("B", 8):
            j.append(J_("Q", "et", [], pol, n=400, max_features="sqrt", leaf=leaf, bootstrap=False, class_weight=None))
    j.append(J_("Q+lbpleft", "et", [], "A", n=400, max_features="sqrt", leaf=3, bootstrap=False, class_weight=None))
    return j


def r2_pair_confirm():
    """Codex: confirm the current best two of QDA, MLP, SVM, HGB, logistic on all 25 folds, with inner scores (for votes);
    inner scores on the tuning folds for the vote members not yet covered."""
    best = pair_best()
    conf = [{**b, "folds": "all", "mode": "both"} for f in ("qda", "mlp", "svm", "hgb", "logreg") for b in best[f]]
    inner = [{**best[f][0], "mode": "inner"} for f in ("mlp", "svm", "hgb", "et")]
    return inner + conf


def r2_pair_votes():
    """Codex round-1 vote list (fixed equal weights for means; stack = standardised scores -> logistic C=0.1)."""
    b = {f: v[0] for f, v in pair_best().items()}
    V = lambda name, how, members, folds="tune": {"kind": "vote", "name": name, "task": "pair", "how": how, "C": 0.1,
                                                  "folds": folds, "members": [b[m] for m in members]}
    v = [V("qda+mlp mean", "mean", ["qda", "mlp"]), V("qda+svm mean", "mean", ["qda", "svm"]), V("qda+hgb mean", "mean", ["qda", "hgb"])]
    for ms in (["qda", "logreg", "mlp"], ["qda", "logreg", "hgb"]):
        v += [V("+".join(ms) + " mean", "mean", ms), V("+".join(ms) + " stack", "stack", ms)]
    v.append(V("qda+logreg+et mean", "mean", ["qda", "logreg", "et"]))
    v += [V("qda+logreg mean", "mean", ["qda", "logreg"], "all"), V("qda+logreg stack", "stack", ["qda", "logreg"], "all")]
    return v


# ----------------------------------------------------------------------------- round 3 (Codex codex/free_r3_pair_answer.md)
def _strip(j):
    return {k: v for k, v in j.items() if k not in ("folds", "mode")}


LA = "lefthog+anchor"
S1_SHIP = {"task": "s1", "fs": "hog", "family": "svm", "prep": ["std", "pca:192"], "policy": "A",
           "params": {"C": 10, "gmult": 1, "class_weight": "balanced"}}
TMPL = {"task": "pair", "fs": "ink", "family": "tmpl", "prep": [], "policy": "O", "params": {}}
SVM3 = _strip(J("pair", LA, "svm", ["std", "pca:96"], "A", C=1, gmult=1, class_weight=None))
QDA3 = _strip(J("pair", LA + "+ink", "qda", ["std", "pca:32"], "B", reg=0.5, priors="orig"))
MLPD = _strip(J("pair", "D", "mlp", ["std", "pca:32", "std"], "A", hidden=[32], alpha=3))
J2_BEST = [SVM3, QDA3, MLPD, TMPL]                 # judge 2 frozen for the judge-1 search


def r4_pair():
    """Codex's final judge-2 round: 6 settings on 25 folds, each as a single replacement in the round-3 pipeline."""
    svm = [_strip(J("pair", LA, "svm", ["std", f"pca:{k}"], "A", C=C, gmult=g, class_weight=None)) for k, C, g in ((128, 1, 1), (96, 1, 0.5), (96, 0.3, 1))]
    qda = [_strip(J("pair", LA + "+ink", "qda", ["std", f"pca:{k}"], "B", reg=r, priors="orig")) for k, r in ((48, 0.5), (32, 0.3), (32, 0.7))]
    jobs = [{**j, "folds": "all", "mode": "both"} for j in svm + qda]
    pipe = lambda name, j2, C=1.0, j1_input=True: {"kind": "pipe", "name": name, "j1": S1_SHIP, "j2": j2, "C": C, "how": "stack",
                                                   "j1_input": j1_input, "folds": "all"}
    specs = [pipe(f"r4 svm {j['prep'][1]} C{j['params']['C']} g{j['params']['gmult']}", [j, QDA3, MLPD, TMPL]) for j in svm]
    specs += [pipe(f"r4 qda {j['prep'][1]} reg{j['params']['reg']}", [SVM3, j, MLPD, TMPL]) for j in qda]
    specs += [pipe("combiner C=0.1", J2_BEST, 0.1), pipe("combiner C=10", J2_BEST, 10.0),
              pipe("combiner without judge 1's pair input", J2_BEST, 1.0, False)]
    return jobs, specs


SCREEN_FIRST = ("hgb", "cat")                      # Codex: 5-fold screen first for these, and for rf / et on the full hog set


def r3_s1():
    """Judge 1: round-1 grids, cheap families directly on all 25 folds; HGB, CatBoost and rf/et on hog screened on 5 folds."""
    direct, screen = [], []
    for j in r1_s1():
        if j["family"] in SCREEN_FIRST or (j["family"] in ("rf", "et") and j["fs"] == "hog"):
            screen.append(j)
        else:
            direct.append({**j, "folds": "all"})
    heavy = [j for j in direct if j["family"] in ("logreg", "linsvm") and j["prep"] in (["std"],) or "chi2" in json.dumps(j["prep"])]
    light = [j for j in direct if j not in heavy]
    return light, heavy, screen


if __name__ == "__main__":
    if sys.argv[1] == "r1":
        for name, jobs in (("pair", r1_pair()), ("s1", r1_s1())):
            (OUT / f"jobs_r1_{name}.json").write_text(json.dumps(jobs, indent=0))
            print(name, len(jobs), "jobs")
    if sys.argv[1] == "r3":
        jobs, specs = r4_pair()
        (OUT / "jobs_r4_pair.json").write_text(json.dumps(jobs, indent=0)); (OUT / "jobs_r4_pipes.json").write_text(json.dumps(specs, indent=0))
        light, heavy, screen = r3_s1()
        for name, js in (("r3_s1_light", light), ("r3_s1_heavy", heavy), ("r3_s1_screen", screen)):
            (OUT / f"jobs_{name}.json").write_text(json.dumps(js, indent=0)); print(name, len(js))
        print("r4 pair", len(jobs), "pipes", len(specs))
    if sys.argv[1] == "r2pair":
        for name, jobs in (("r2_pair", r2_pair()), ("r2_pair_confirm", r2_pair_confirm()), ("r2_pair_votes", r2_pair_votes())):
            (OUT / f"jobs_{name}.json").write_text(json.dumps(jobs, indent=0))
            print(name, len(jobs), "jobs")
