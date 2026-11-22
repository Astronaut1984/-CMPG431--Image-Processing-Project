"""
report_pdf.py - build AbdallahComparison.pdf, AliComparison.pdf and Comparison.pdf from the run files.

    py -3.13 -m comparison.report_pdf            (from Abdallah/; needs Microsoft Edge for the PDF)

Inputs: comparison/results/{abdallah,ali}_runs.json (comparison/common.py), the 23 active splits, the damage
labels (research/results/defect_labels.csv: "clean" = a photo with no damage label at all) and the
split judgement (comparison/results/ali_splits_judgement.json). Every number is computed here from
per-photo predictions. Style and metric definitions follow research/results_pdf.py (results.pdf).
Outputs: Abdallah/AbdallahComparison.pdf, ali/AliComparison.pdf, Abdallah/Comparison.pdf.
"""
import csv
import json
import subprocess

import numpy as np

from comparison import common as C

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CLS = ["S20", "S30", "Trucks", "Prio", "Straight"]
FAM = {"ali": "Ali's 10 splits (15% test, 1 fold shuffle each)",
       "locked": "Our locked test (20%) x 3 fold shuffles",
       "new": "10 new tests (20%), 1 fold shuffle each"}
PIPE = {"abdallah": "Abdallah", "ali": "Ali"}
CSS = """body{font-family:'Segoe UI',Arial,sans-serif;margin:28px;color:#1d1d1d;font-size:11px}
h1{font-size:24px;margin:0 0 8px} h2{font-size:17px;margin:18px 0 6px} p{margin:4px 0}
.box{background:#eef3fa;border-left:4px solid #1f3864;padding:8px 12px;margin:10px 0}
.win{background:#e9f6ec;border-left:4px solid #1e7b34;padding:10px 14px;margin:10px 0;font-size:13px}
table{border-collapse:collapse;width:100%;margin-top:10px} th{background:#1f3864;color:#fff;text-align:left;padding:6px;font-size:10.5px}
td{border:1px solid #c8c8c8;padding:5px;vertical-align:top} tr.sec td{background:#dfe8f3;font-weight:bold} td.cls{font-size:9.5px}
td.a{background:#e9f6ec} .pb{page-break-before:always}"""
METRIC_BOX = """<div class=box><b>Weighted F1 and macro F1</b> (both 0 to 1, higher is better)<br>
For each sign: precision = share of its answers that were right; recall = share of its photos recognised; F1 = 2 x precision x recall / (precision + recall).<br>
<b>Weighted F1</b> averages the 5 F1 values weighted by each sign's number of photos. It is <b>the grader's score</b>. Big classes (Speed 30) dominate it.<br>
<b>Macro F1</b> is the plain average of the 5 F1 values: every sign counts the same, so a weak rare sign (Speed 20) pulls it down clearly. It is the warning light for Speed 20; it is not what is graded.</div>"""


# ----------------------------------------------------------------------------- numbers
def cmat(y, p):
    m = np.zeros((5, 5), int)
    np.add.at(m, (y, p), 1)
    return m


def sc(cm):
    cm = np.asarray(cm, float)
    n, tp, sup, pr = cm.sum(), np.diag(cm), cm.sum(1), cm.sum(0)
    p = np.divide(tp, pr, out=np.zeros(5), where=pr > 0)
    r = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(5), where=(p + r) > 0)
    present = sup > 0
    return {"n": int(n), "err": int(n - tp.sum()), "acc": tp.sum() / n, "wf1": (f * sup).sum() / n,
            "mf1": f[present].mean(), "cls_err": (sup - tp).astype(int), "s20": r[0] if sup[0] else None}


def units(run, splits, clean):
    """Every scored unit of one pipeline: {block: {unit id: confusion matrix}} + per-fold mistakes."""
    y = np.array(run["photos"]["labels"])
    fam = {s["id"]: s["family"] for s in splits}
    tfam = {s["test_id"]: s["family"] for s in splits}
    out = {k: {} for k in ("folds", "folds_clean", "folds_damaged", "test", "test_clean", "test_damaged",
                           "outside_clean", "outside_damaged")}
    per_fold = {}
    for sid, r in run["splits"].items():
        p, fo = np.array(r["fold_pred"]), np.array(r["fold_of_photo"])
        m = fo > 0
        out["folds"][sid] = cmat(y[m], p[m])
        out["folds_clean"][sid] = cmat(y[m & clean], p[m & clean])
        out["folds_damaged"][sid] = cmat(y[m & ~clean], p[m & ~clean])
        per_fold[sid] = [int(np.sum((p != y) & (fo == k))) for k in range(1, 6)]
    for tid, r in run["tests"].items():
        p = np.array(r["test_pred"])
        m = p >= 0
        out["test"][tid] = cmat(y[m], p[m])
        out["test_clean"][tid] = cmat(y[m & clean], p[m & clean])
        out["test_damaged"][tid] = cmat(y[m & ~clean], p[m & ~clean])
        for kind in ("clean", "damaged"):
            out[f"outside_{kind}"][tid] = cmat(np.array(run["outside"][kind]["labels"]), np.array(r[f"outside_{kind}"]))
    return out, per_fold, fam, tfam


def avg(cms):
    S = [sc(c) for c in cms]
    s20 = [s["s20"] for s in S if s["s20"] is not None]
    return {"k": len(S), "n": np.mean([s["n"] for s in S]), "err": np.mean([s["err"] for s in S]),
            "err_min": min(s["err"] for s in S), "err_max": max(s["err"] for s in S),
            "acc": np.mean([s["acc"] for s in S]), "wf1": np.mean([s["wf1"] for s in S]),
            "mf1": np.mean([s["mf1"] for s in S]), "cls_err": np.mean([s["cls_err"] for s in S], axis=0),
            "share": np.mean([s["cls_err"][0] / s["err"] for s in S if s["err"]]) if any(s["err"] for s in S) else None,
            "s20": np.mean(s20) if s20 else None}


# ----------------------------------------------------------------------------- html rows
def tr_one(num, name, cm, note=""):
    s = sc(cm)
    cls_txt = " ".join(f"{c}&nbsp;{int(v)}" for c, v in zip(CLS, s["cls_err"]))
    share = format(s["cls_err"][0] / s["err"], ".0%") if s["err"] else "-"
    s20 = format(s["s20"], ".0%") if s["s20"] is not None else "-"
    return (f"<tr><td>{num}</td><td>{name}</td><td>{s['n']:,}</td><td><b>{s['err']}</b></td><td>{s['acc']:.2%}</td>"
            f"<td>{s['wf1']:.4f}</td><td>{s['mf1']:.4f}</td><td class=cls>{cls_txt}</td><td>{share}</td><td>{s20}</td><td>{note}</td></tr>")


def tr_avg(num, name, a, note=""):
    cls_txt = " ".join(f"{c}&nbsp;{v:.1f}" for c, v in zip(CLS, a["cls_err"]))
    share = format(a["share"], ".0%") if a["share"] is not None else "-"
    s20 = format(a["s20"], ".1%") if a["s20"] is not None else "-"
    return (f"<tr><td>{num}</td><td>{name}</td><td>{a['n']:,.0f} each, {a['k']} runs</td>"
            f"<td><b>{a['err']:.1f}</b> ({a['err_min']}&ndash;{a['err_max']})</td><td>{a['acc']:.2%}</td><td>{a['wf1']:.4f}</td>"
            f"<td>{a['mf1']:.4f}</td><td class=cls>{cls_txt}</td><td>{share}</td><td>{s20}</td><td>{note}</td></tr>")


def sec(title, cols=11):
    return f"<tr class=sec><td colspan={cols}>{title}</td></tr>"


HEAD = ("<table><tr><th>#</th><th>Run</th><th>Photos tested</th><th>Mistakes (fewer = better)</th><th>Accuracy</th>"
        "<th>Weighted F1</th><th>Macro F1</th><th>Mistakes per class</th><th>Speed 20 share of the mistakes</th>"
        "<th>Speed 20 read correctly</th><th>Note</th></tr>")


def splits_html(judge, splits):
    rows = {r["test_id"]: r for r in judge["splits"]}
    ali = [r for r in judge["splits"] if r["family"] == "ali"]
    ours = [rows["locked"]] + [rows[f"new{i:02d}"] for i in range(1, 11)]
    d = lambda r: np.mean([r["per_class"][str(c)]["distance"] if str(c) in r["per_class"] else r["per_class"][c]["distance"]
                           for c in range(1, 5)])
    cov = judge["coverage"]
    ref15 = np.mean([judge["random_reference_distance_15pct"][str(c)] for c in range(1, 5)])
    return f"""<div class=box><b>The {len(splits)} splits</b> (one split = a test of whole signs + 5 folds over the other signs; every photo of a sign stays together)<br>
<b>Ali's 10</b> (ali/splits): 35 test signs (15%, 1,050 photos), 1 Speed 20 sign per test. Checked: no leaks, every photo in exactly one place, every fold checks a Speed 20 sign.
Weak points: the test's damage mix is <b>not balanced</b> (damage distance {np.mean([d(r) for r in ali]):.3f} on average; a plain random 15% draw gives {ref15:.3f}, so they are as unbalanced as random);
over the 10 tests <b>{cov['ali']['signs_never_tested']} of 232 signs are never tested</b> and only {len(cov['ali']['speed20_signs_ever_tested'])} of the 7 Speed 20 signs ever are.<br>
<b>Ours, 11 tests</b> (the locked one + 10 new, built by the locked-test rule): 47 signs (20%, 1,410 photos), 2 Speed 20 signs each, damage distance {np.mean([d(r) for r in ours]):.3f}
(about 8x more balanced than Ali's); together {cov['locked+new']['signs_never_tested']} of 232 signs are never tested, all 7 Speed 20 signs are. The locked test has 3 fold shuffles, each new test 1 (2 more per new test were built,
20 in all, but skipped to save time: the laptop could not carry the extra hours).<br>
<b>Protocol, identical for both pipelines:</b> folds = 5 models per split, each photo predicted by the model that never saw its sign. Test = one model per test, trained on <b>all</b> non-test signs
(shuffles sharing a test share it), also scored on the outside test (2,250 GTSRB test photos of 75 signs never trained on, clean and with one teacher-style damage each).
Internal "clean" photos = no damage label at all (1,629 of 6,960); "damaged" = any label (covered, glare, streaks, dark, washed, blurry, small).</div>"""


def pipeline_html(key, run, splits, clean, judge):
    U, per_fold, fam, tfam = units(run, splits, clean)
    name = PIPE[key]
    rows, n = [], 0

    def add(r):
        nonlocal n
        n += 1
        rows.append(r.replace("<tr><td>#</td>", f"<tr><td>{n}</td>"))

    def add_avg(label, cms, note=""):
        if cms:
            add(tr_avg("#", label, avg(cms), note))

    order_s = [s["id"] for s in splits if s["id"] in U["folds"]]
    order_t = list(dict.fromkeys(s["test_id"] for s in splits if s["test_id"] in U["test"]))
    rows.append(sec("A. Averages (one value per split or per test model, then averaged; brackets = best&ndash;worst)"))
    for f in ("ali", "locked", "new"):
        ids = [s for s in order_s if fam[s] == f]
        if ids:
            add_avg(f"Folds: {FAM[f]}", [U['folds'][s] for s in ids])
    add_avg("<b>Folds: all splits</b>", [U['folds'][s] for s in order_s], "every pool photo once per split")
    for f in ("ali", "locked", "new"):
        ids = [t for t in order_t if tfam[t] == f]
        if ids:
            add_avg(f"Test: {FAM[f].split(' x')[0].split(' (')[0]}", [U['test'][t] for t in ids])
    add_avg("<b>Test: all internal tests</b>", [U['test'][t] for t in order_t], "21 different tests")
    add_avg("<b>Outside test, clean photos</b>", [U['outside_clean'][t] for t in order_t], "one score per test model")
    add_avg("<b>Outside test, damaged photos</b>", [U['outside_damaged'][t] for t in order_t], "teacher-style damage, 1 per photo")
    add_avg("Folds, clean photos only", [U['folds_clean'][s] for s in order_s])
    add_avg("Folds, damaged photos only", [U['folds_damaged'][s] for s in order_s])
    add_avg("Tests, clean photos only", [U['test_clean'][t] for t in order_t])
    add_avg("Tests, damaged photos only", [U['test_damaged'][t] for t in order_t])
    rows.append(sec("B. Every split: its 5 folds together (each pool photo predicted once)"))
    for s in order_s:
        add(tr_one("#", s, U["folds"][s], "per fold: " + " / ".join(map(str, per_fold[s]))
                   + f"; {run['splits'][s]['seconds'] / 60:.1f} min"))
    rows.append(sec("C. Every internal test (model trained on all non-test signs)"))
    for t in order_t:
        add(tr_one("#", t, U["test"][t], FAM[tfam[t]].split(" (")[0]))
    rows.append(sec("D. Outside test, clean photos (2,250), scored by each test model"))
    for t in order_t:
        add(tr_one("#", f"model of {t}", U["outside_clean"][t]))
    rows.append(sec("E. Outside test, damaged photos (2,250), scored by each test model"))
    for t in order_t:
        add(tr_one("#", f"model of {t}", U["outside_damaged"][t]))
    missing = ""
    if len(order_s) < len(splits) or len(order_t) < 21:
        missing = (f"<p><b>Incomplete run:</b> {len(order_s)} of {len(splits)} splits and {len(order_t)} of 21 tests "
                   f"are scored so far.</p>")
    about = {"abdallah": "Today's shipped pipeline (train.py recipe, unchanged): crop 15%, equalise, signed HOG on gray + redness map, LBP, "
                         "PCA 192, RBF SVM, Speed 20 vs 30 specialist + combiner; training copies: Speed 20 jitter x10, one damaged copy, 12%/18% crops.",
             "ali": "Ali's current control panel (the champion in his notebook and ali/models/model.joblib): BASELINE mode, 48x48 reflect canvas, "
                    "signed HOG + HSV colour histogram + shape + LBP + spatial disc colour (4,998 numbers), StandardScaler + CatBoost "
                    "(600 trees, depth 6, rate 0.05, balanced, GPU). Run with Ali's own code, unchanged, except two things that change speed, not the model: "
                    "his GPU check needs XGBoost (not installed here), so the runner tells it the GPU CatBoost sees is there; and CatBoost's "
                    "resource settings are lowered (8 CPU threads, half the GPU memory, 256 MB locked RAM) to keep the laptop usable."}[key]
    body = (f"<h1>{name}'s pipeline on {len(splits)} splits + the outside test</h1><p>{about}</p>{missing}"
            f"<p>Mistakes are wrong photos. Section A is the headline; B&ndash;E list every split, test and outside score.</p>"
            f"{splits_html(judge, splits)}{METRIC_BOX}{HEAD}{''.join(rows)}</table>")
    return body, U, per_fold, fam, tfam


# ----------------------------------------------------------------------------- head to head
def head_to_head(A, B, splits):
    """A, B = units() of Abdallah and Ali. Returns the html of the verdict page."""
    UA, pfA, fam, tfam = A
    UB, pfB, _, _ = B
    order_s = [s["id"] for s in splits if s["id"] in UA["folds"] and s["id"] in UB["folds"]]
    order_t = [t for t in dict.fromkeys(s["test_id"] for s in splits) if t in UA["test"] and t in UB["test"]]
    blocks = [("Folds: Ali's 10 splits", "folds", [s for s in order_s if fam[s] == "ali"]),
              ("Folds: our locked test, 3 shuffles", "folds", [s for s in order_s if fam[s] == "locked"]),
              ("Folds: 10 new tests, 1 shuffle each", "folds", [s for s in order_s if fam[s] == "new"]),
              ("<b>Folds: all splits</b>", "folds", order_s),
              ("Tests: Ali's 10", "test", [t for t in order_t if tfam[t] == "ali"]),
              ("Tests: ours (locked + 10 new)", "test", [t for t in order_t if tfam[t] != "ali"]),
              ("<b>Tests: all internal tests</b>", "test", order_t),
              ("<b>Outside test, clean</b>", "outside_clean", order_t),
              ("<b>Outside test, damaged</b>", "outside_damaged", order_t),
              ("Folds, clean photos only", "folds_clean", order_s),
              ("Folds, damaged photos only", "folds_damaged", order_s),
              ("Tests, clean photos only", "test_clean", order_t),
              ("Tests, damaged photos only", "test_damaged", order_t)]
    # The verdict is decided by MACRO F1 (the user's choice, 2026-11-20): every sign counts the same, so Speed 20
    # (7 of 232 signs) weighs as much as Speed 30. Weighted F1 and mistakes are still shown.
    def who(fa, fb):
        return "Abdallah" if fa > fb + 1e-12 else "Ali" if fb > fa + 1e-12 else "tie"

    rows, tally, close = [], {"A": 0, "B": 0, "tie": 0}, []
    for label, key, ids in blocks:
        if not ids:
            continue
        a, b = avg([UA[key][i] for i in ids]), avg([UB[key][i] for i in ids])
        runs = [who(sc(UA[key][i])["mf1"], sc(UB[key][i])["mf1"]) for i in ids]
        wa, wb, ti = runs.count("Abdallah"), runs.count("Ali"), runs.count("tie")
        win = who(a["mf1"], b["mf1"])
        if "<b>" in label:
            tally["A" if win == "Abdallah" else "B" if win == "Ali" else "tie"] += 1
            if abs(a["mf1"] - b["mf1"]) < 0.0005:          # a hair's width: say so instead of calling it a win
                close.append(f"{label.replace('<b>', '').replace('</b>', '')} ({a['mf1']:.4f} vs {b['mf1']:.4f}; "
                             f"run by run Abdallah {wa}, Ali {wb})")
        ca, cb = ("a", "") if win == "Abdallah" else ("", "a") if win == "Ali" else ("", "")
        s20a = f"{a['s20']:.1%}" if a["s20"] is not None else "-"
        s20b = f"{b['s20']:.1%}" if b["s20"] is not None else "-"
        rows.append(f"<tr><td>{label}</td><td>{len(ids)}</td><td class={ca}><b>{a['mf1']:.4f}</b><br>{a['acc']:.2%}, {a['err']:.1f} wrong<br>weighted {a['wf1']:.4f}, S20 {s20a}</td>"
                    f"<td class={cb}><b>{b['mf1']:.4f}</b><br>{b['acc']:.2%}, {b['err']:.1f} wrong<br>weighted {b['wf1']:.4f}, S20 {s20b}</td>"
                    f"<td>{a['mf1'] - b['mf1']:+.4f}</td><td>Abdallah {wa} &middot; Ali {wb} &middot; tie {ti}</td><td><b>{win}</b></td></tr>")
    per = []
    for s in order_s:
        fa, fb = sc(UA["folds"][s]), sc(UB["folds"][s])
        per.append(f"<tr><td>{s}</td><td>folds ({fa['n']:,} photos)</td><td>{fa['mf1']:.4f} ({fa['err']} wrong)</td>"
                   f"<td>{fb['mf1']:.4f} ({fb['err']} wrong)</td><td>{who(fa['mf1'], fb['mf1'])}</td></tr>")
    for t in order_t:
        for key, lab in (("test", "internal test"), ("outside_clean", "outside clean"), ("outside_damaged", "outside damaged")):
            fa, fb = sc(UA[key][t]), sc(UB[key][t])
            per.append(f"<tr><td>{t}</td><td>{lab} ({fa['n']:,} photos)</td><td>{fa['mf1']:.4f} ({fa['err']} wrong)</td>"
                       f"<td>{fb['mf1']:.4f} ({fb['err']} wrong)</td><td>{who(fa['mf1'], fb['mf1'])}</td></tr>")
    overall = "Abdallah" if tally["A"] > tally["B"] else "Ali" if tally["B"] > tally["A"] else "neither (split)"
    verdict = (f"<div class=win><b>Winner on average, by macro F1: {overall}.</b> Of the {sum(tally.values())} headline averages "
               f"(bold rows: folds, internal tests, outside clean, outside damaged) Abdallah wins {tally['A']}, Ali wins {tally['B']}"
               f"{', tie ' + str(tally['tie']) if tally['tie'] else ''}. Macro F1 gives every sign the same weight, so Speed 20 "
               f"(the rare sign) counts as much as Speed 30. Run-by-run wins (also by macro F1) are in the second-last column."
               + (f" <b>Practically a tie</b> (averages less than 0.0005 apart): {'; '.join(close)}." if close else "")
               + "</div>")
    table = ("<table><tr><th>What is averaged</th><th>Runs</th><th>Abdallah: macro F1, accuracy, mistakes</th>"
             "<th>Ali: macro F1, accuracy, mistakes</th><th>Macro F1, Abdallah minus Ali</th><th>Higher macro F1, run by run</th>"
             "<th>Higher average macro F1</th></tr>" + "".join(rows) + "</table>")
    per_table = ("<h2>Every split and every test, head to head (macro F1, higher = better; mistakes in brackets)</h2><table><tr>"
                 "<th>Split / test</th><th>What</th><th>Abdallah</th><th>Ali</th><th>Higher macro F1</th></tr>" + "".join(per) + "</table>")
    return verdict, table, per_table


def full_html():
    """Both pipelines trained once on ALL 6,960 photos (every sign), scored on the outside test (run_full.py)."""
    rep = C.load_results(C.RESULTS / "full_runs.json")
    if not rep or "Abdallah" not in rep or "Ali" not in rep:
        return ""
    rows = []
    for kind in ("clean", "damaged"):
        yt = np.array(rep["outside"][kind])
        for name in ("Abdallah", "Ali"):
            rows.append(tr_one("#", f"{name}, outside {kind}", cmat(yt, np.array(rep[name][f"outside_{kind}"])),
                               f"train + predict {rep[name]['seconds'] / 60:.1f} min").replace("<tr><td>#</td>", "<tr><td></td>"))
    return ("<h2>Final models: trained once on ALL 6,960 training photos, scored on the outside test</h2>"
            "<p>Unlike the rows above (21 models, each missing its test signs), here each pipeline is trained once on every "
            "training sign, as it would be shipped, then answers the same 2,250 clean and 2,250 damaged outside photos. "
            "One model each, so one score each (no average).</p>" + HEAD + "".join(rows) + "</table>")


def to_pdf(html, pdf, scratch_name):
    tmp = C.RESULTS / scratch_name
    tmp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{html}</body></html>",
                   encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    tmp.resolve().as_uri()], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written", pdf)


def main():
    splits = C.active_splits()
    lab = {r["file_name"]: r["clean"] == "1" for r in csv.DictReader(open(C.ABD / "research" / "results" / "defect_labels.csv",
                                                                           encoding="utf-8"))}
    judge = json.loads((C.RESULTS / "ali_splits_judgement.json").read_text(encoding="utf-8"))
    parts = {}
    for key, pdf in (("abdallah", C.ABD / "AbdallahComparison.pdf"), ("ali", C.REPO / "ali" / "AliComparison.pdf")):
        run = C.load_results(C.RESULTS / f"{key}_runs.json")
        if run is None:
            print(f"no {key} results yet; skipped")
            continue
        clean = np.array([lab[n] for n in run["photos"]["names"]])
        body, *U = pipeline_html(key, run, splits, clean, judge)
        to_pdf(body, pdf, f"{key}_report.html")
        parts[key] = (body, U)
    if len(parts) == 2:
        verdict, table, per = head_to_head(parts["abdallah"][1], parts["ali"][1], splits)
        html = (f"<h1>Comparison: Abdallah's vs Ali's pipeline</h1>"
                f"<p>Both pipelines ran on the same {len(splits)} splits and the same outside test, with the same protocol. "
                f"Green = the better one on that row. Pages after this summary are AbdallahComparison.pdf and AliComparison.pdf, unchanged.</p>"
                f"{verdict}{table}{full_html()}{splits_html(judge, splits)}{METRIC_BOX}{per}"
                f"<div class=pb></div>{parts['abdallah'][0]}<div class=pb></div>{parts['ali'][0]}")
        to_pdf(html, C.ABD / "Comparison.pdf", "comparison_report.html")


if __name__ == "__main__":
    main()
