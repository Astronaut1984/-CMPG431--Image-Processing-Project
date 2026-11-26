"""
free_report.py - build Abdallah/Techniques/FreeSearch.pdf: the free model search (every family with its own features,
tuned round by round under Codex critique, then votes and complete pipelines).

    py -3.13 -m Techniques.free_report            (from Abdallah/; needs Microsoft Edge for the PDF)

Reads results/free (per-setting scores), results/stack (votes and pipelines, 25 folds and tests) and free/FROZEN.json
(the choice, written before any test score was read). Style and metric helpers come from comparison/report_pdf.py.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from comparison import common as C  # noqa: E402
from comparison.report_pdf import CSS, EDGE, HEAD, METRIC_BOX, avg, cmat, sc, sec, tr_avg  # noqa: E402
from exploration import common as E  # noqa: E402
from Techniques import free  # noqa: E402

STACK = HERE / "results" / "stack"
FAM = {"svm": "RBF SVM", "linsvm": "Linear SVM", "logreg": "Logistic regression", "knn": "k nearest neighbours", "lda": "LDA (shrinkage)",
       "qda": "QDA (regularised)", "gnb": "Gaussian naive Bayes", "mda": "Mixture discriminant (Gaussian mixtures)", "rf": "Random forest",
       "et": "Extra trees", "hgb": "HistGradientBoosting", "cat": "CatBoost (GPU)", "mlp": "MLP (neural net)", "tmpl": "Digit templates"}
FS = {"hog": "today's 5-class features (4,544)", "U": "U: unsigned HOG + LBP + colour (2,132)", "T": "T: coarse HOG + colour + moments + thumbnails (590)",
      "Tp": "T + LBP (826)", "D": "D: digit + anchored digit (5,808)", "Q": "Q: compact digit shape (707)", "digit": "today's digit features (4,260)",
      "lefthog+anchor": "left-digit HOG + anchored digit (1,980)", "lefthog+anchor+ink": "same + digit thumbnail (2,172)",
      "lefthog+anchor+struct": "same + zoning/crossings (2,063)", "anchor": "anchored digit (1,548)", "ink": "aligned digit thumbnail (192)",
      "Q+lbpleft": "Q + digit LBP (943)", "dsift+struct": "dense SIFT + zoning (851)", "lefthog": "left-digit HOG (432)",
      "lefthog+lbpleft": "left-digit HOG + LBP (668)"}


def rows(task, folds):
    out = []
    for p in free.jglob(free.OUT):
        r = free.jload(p)
        if r["task"] == task and r.get("folds", "tune") == folds:
            out.append(r)
    return out


def stacks():
    return [free.jload(p) for p in free.jglob(STACK)]


def setting(r):
    pr = " &gt; ".join(r.get("prep") or []) or "raw"
    pa = ", ".join(f"{k}={v}" for k, v in r["params"].items() if k not in ("class_weight",) or v)
    return f"{FS.get(r['fs'], r['fs'])}<br><small>{pr}; policy {r.get('policy', 'A')}; {pa}</small>"


def directions(r, y):
    a = b = 0
    for v in r["splits"].values():
        yt, pr = y[np.array(v["photos"])], np.array(v["pred"])
        a += int(np.sum((yt == 0) & (pr == 1)))
        b += int(np.sum((yt == 1) & (pr == 0)))
    return a, b


def family_table(task, y):
    """Best setting per family on all 25 folds (or on the 5-fold screen when never run on 25 folds)."""
    A, T = rows(task, "all"), rows(task, "tune")
    fams = sorted({r["family"] for r in A + T})
    key = (lambda r: (r["errors"],)) if task == "pair" else (lambda r: (r["outside_pair"], r["errors"]))
    out = []
    for f in fams:
        a = [r for r in A if r["family"] == f]
        t = [r for r in T if r["family"] == f]
        b = min(a, key=key) if a else min(t, key=key)
        where = "25 folds" if a else "5-fold screen only"
        tb = min(t, key=key) if t else None
        extra = ("%d / %d" % directions(b, y)) if task == "pair" else str(b["outside_pair"])
        out.append(((0 if a else 1,) + key(b), f"<tr><td><b>{FAM.get(f, f)}</b></td><td>{len(a)} + {len(t)}</td><td>{setting(b)}</td><td>{where}</td>"
                            f"<td><b>{b['errors']}</b></td><td>{extra}</td>"
                            f"<td>{tb['errors'] if tb else '-'}{'' if task == 'pair' or not tb else ' (' + str(tb['outside_pair']) + ')'}</td></tr>"))
    head = ("<table><tr><th>Family</th><th>Settings (25 folds + screen)</th><th>Best setting: features, preparation, training policy, parameters</th>"
            "<th>Scored on</th><th>Mistakes</th><th>" + ("20&rarr;30 / 30&rarr;20" if task == "pair" else "Outside the 20/30 pair") +
            "</th><th>Best on the 5-fold screen</th></tr>")
    return head + "".join(r for _, r in sorted(out)) + "</table>"


def stack_table(kind, flt, y):
    S = [s for s in stacks() if s["spec"]["kind"] == kind and s["spec"].get("folds") == "all" and flt(s)]
    S.sort(key=lambda s: (s["errors"], s["outside_pair"]))
    seen, uniq = {}, []                                  # one row per distinct spec; other names listed as aliases
    for s in S:
        k = json.dumps({a: b for a, b in s["spec"].items() if a != "name"}, sort_keys=True)
        if k in seen:
            seen[k]["spec"]["name"] = seen[k]["spec"].get("name", "") + " = " + s["spec"].get("name", "")
        else:
            seen[k] = json.loads(json.dumps(s)); uniq.append(seen[k])
    S = uniq
    out = []
    for s in S:
        per = " / ".join(str(s["mistakes_per_split"][k]) for k in sorted(s["mistakes_per_split"]))
        mf = np.mean(list(s["macro_f1_per_split"].values()))
        out.append(f"<tr><td>{s['spec'].get('name', '')}</td><td><b>{s['errors']}</b></td><td>{s['outside_pair']}</td>"
                   f"<td>{s['20->30']} / {s['30->20']}</td><td>{per}</td><td>{mf:.4f}</td></tr>")
    return ("<table><tr><th>Name</th><th>Mistakes (25 folds)</th><th>Outside the 20/30 pair</th><th>20&rarr;30 / 30&rarr;20</th>"
            "<th>Per split (" + ", ".join(sorted(S[0]["mistakes_per_split"])) + ")</th><th>Macro F1 (mean of splits)</th></tr>" + "".join(out) + "</table>") if S else ""


def by_name(name, folds):
    for s in stacks():
        if s["spec"].get("name") == name and s["spec"].get("folds") == folds:
            return s
    raise KeyError((name, folds))


def units_cv(s, y):
    per = {}
    for k, v in s["splits"].items():
        sid = k.split("/")[0]
        per.setdefault(sid, ([], []))
        per[sid][0].extend(y[np.array(v["photos"])].tolist()); per[sid][1].extend(v["pred"])
    return {sid: cmat(np.array(a), np.array(b)) for sid, (a, b) in per.items()}


def units_tests(s, y, oy):
    out = {"test": {}, "outside_clean": {}, "outside_damaged": {}}
    for sid, r in s["tests"].items():
        te = np.array(r["test_photos"])
        out["test"][sid] = cmat(y[te], np.array(r["test_pred"]))
        for k in ("clean", "damaged"):
            out[f"outside_{k}"][sid] = cmat(oy[k], np.array(r[f"outside_{k}"]))
    return out


def main():
    _, y, _, _ = E.photos()
    oy = {k: C.outside_files(k)[1] for k in ("clean", "damaged")}
    fz = json.loads((HERE / "free" / "FROZEN.json").read_text())                 # the choice, written before the tests
    tx = json.loads((HERE / "free" / "report_text.json").read_text())           # report wording (written after the tests)
    rows_ = []
    U = []
    for label, name, cls in tx["headline"]:
        U.append((label, cls, units_cv(by_name(name, "all"), y), units_tests(by_name(name + " [tests]", "tests"), y, oy)))
    for title, key in (("<b>Folds: 5 splits x 5 folds</b> (every pool photo once per split; development numbers)", None),
                       ("<b>Tests: 5 split tests</b> (scored once, after freezing; signs overlap the other splits' folds)", "test"),
                       ("<b>Outside test, clean</b> (2,250 photos, 5 test models; the independent test)", "outside_clean"),
                       ("<b>Outside test, damaged</b> (2,250 photos, 5 test models; the independent test)", "outside_damaged")):
        rows_.append(sec(title))
        for label, cls, cv, ts in U:
            src = cv if key is None else ts[key]
            r = tr_avg("", label, avg([src[s] for s in sorted(src)]))
            rows_.append(r.replace("<tr>", "<tr class=best>", 1) if cls == "best" else r)
    frozen = (f"<div class=box><b>Frozen before the tests</b> (free/FROZEN.json, {fz['frozen_at']}): {fz['frozen']}. Rule: {fz['rule']} "
              f"25-fold scores: {', '.join(f'{k} {v}' for k, v in fz['scores_25_folds'].items())}.</div>")
    html = (f"<h1>Free model search</h1><p>{tx['intro']}</p>"
            f"<div class=win>{tx['summary_html']}</div><div class=box>{tx['how_html']}</div>{METRIC_BOX}"
            f"<h2>Results: the frozen choice, the new judge 2 alone, F and the shipped model (green = F, the pipeline to keep)</h2>"
            + HEAD.replace("<table>", "<table class=hh>") + "".join(rows_) + "</table>" + frozen +
            f"<div class=pb></div><h2>Judge 2 (Speed 20 vs 30): every family's best, on true Speed 20/30 photos</h2>"
            f"<p>Each family had its own features, preparation and training policy, tuned in rounds under Codex critique. 25-fold numbers are "
            f"9,750 scorings of the 2,430 Speed 20/30 photos; the 5-fold screen had 2,010 scorings and only 6 Speed 20 sign-folds, which is why it ranked badly.</p>"
            f"{family_table('pair', y)}"
            f"<h2>Judge 2 votes (alone, 25 folds)</h2>{stack_table('vote', lambda s: s['spec'].get('task') == 'pair', y)}"
            f"<div class=pb></div><h2>Judge 1 (5 classes): every family's best</h2><p>Ranked by mistakes outside the Speed 20/30 pair "
            f"(judge 2 cannot fix those). Shipped judge 1 = RBF SVM on today's features: 271 (50) on 25 folds.</p>{family_table('s1', y)}"
            f"<div class=pb></div><h2>Complete pipelines (25 folds; judge 2 frozen unless named)</h2>{stack_table('pipe', lambda s: True, y)}"
            f"<div class=box>{tx['codex_html']}</div><div class=box>{tx['caveats_html']}</div>")
    tmp = HERE / "results" / "free_report.html"
    tmp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS} tr.best td{{background:#e9f6ec}}</style></head><body>{html}</body></html>",
                   encoding="utf-8")
    pdf = HERE / "FreeSearch.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", tmp.resolve().as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written", pdf)


if __name__ == "__main__":
    main()
