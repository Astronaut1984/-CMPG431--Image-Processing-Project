"""results_pdf.py - rebuild Abdallah/results.pdf: every run, one row each, all metrics from confusion matrices.

    py -3.13 -m research.results_pdf          (from Abdallah/; needs Microsoft Edge for the PDF)
"""
import json
import pathlib
import subprocess

import numpy as np

ABD = pathlib.Path(__file__).resolve().parent.parent
RES = ABD / "research" / "results"
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
CLS = ["S20", "S30", "Trucks", "Prio", "Straight"]


def sc(cm):
    cm = np.asarray(cm, float)
    n, tp, sup, pr = cm.sum(), np.diag(cm), cm.sum(1), cm.sum(0)
    p = np.divide(tp, pr, out=np.zeros(5), where=pr > 0)
    r = np.divide(tp, sup, out=np.zeros(5), where=sup > 0)
    f = np.divide(2 * p * r, p + r, out=np.zeros(5), where=(p + r) > 0)
    present = sup > 0
    return {"n": int(n), "err": int(n - tp.sum()), "acc": tp.sum() / n, "wf1": (f * sup).sum() / n,
            "mf1": f[present].mean(), "cls_err": (sup - tp).astype(int), "s20": r[0] if sup[0] else None}


def row(num, name, cms, note=""):
    S = [sc(c) for c in cms]
    j = lambda vals: " / ".join(vals)
    cls = np.mean([s["cls_err"] for s in S], axis=0)
    cls_txt = " ".join(f"{c}&nbsp;{v:.1f}" if len(S) > 1 else f"{c}&nbsp;{int(v)}" for c, v in zip(CLS, cls))
    err = j(str(s["err"]) for s in S)
    acc = j(format(s["acc"], ".2%") for s in S)
    wf1 = j(format(s["wf1"], ".4f") for s in S)
    mf1 = j(format(s["mf1"], ".4f") for s in S)
    s20 = j(format(s["s20"], ".0%") if s["s20"] is not None else "-" for s in S)
    share = j(format(s["cls_err"][0] / s["err"], ".0%") if s["err"] else "-" for s in S)
    photos = f"{S[0]['n']:,}" + (" each" if len(S) > 1 else "")
    return (f"<tr><td>{num}</td><td>{name}</td><td>{photos}</td><td><b>{err}</b></td><td>{acc}</td><td>{wf1}</td><td>{mf1}</td>"
            f"<td class=cls>{cls_txt}</td><td>{share}</td><td>{s20}</td><td>{note}</td></tr>")


def section(title):
    return f"<tr class=sec><td colspan=11>{title}</td></tr>"


def main():
    rows, n = [], 0

    def add(name, cms, note=""):
        nonlocal n
        n += 1
        rows.append(row(n, name, cms, note))

    h = json.loads((RES / "train_holdout_cv.json").read_text())
    rows.append(section("A. Old split: random locked test (47 signs) + 5 folds"))
    add("Shipped model, crop 15% (train.py): 5 folds", [h["cross_validation"]["confusion_matrix"]], "5,550 fold photos")
    add("Shipped model: old locked test", [h["test"]["confusion_matrix"]], "1,410 test photos")

    rows.append(section("B. New split: chosen locked test (sealed) + 3 shuffles x 5 folds (5,550 photos each)"))
    nf = lambda f: [s["confusion_matrix"] for s in json.loads((RES / f"{f}.json").read_text())["shuffles"]]
    add("Crop 15% (today's pipeline) = baseline", nf("newfolds_baseline"), "Reference: a change must beat it on all 3 shuffles")
    for f, label in (("newfolds_crop10", "Crop 10%"), ("newfolds_crop08", "Crop 8%"), ("newfolds_crop05", "Crop 5%")):
        if (RES / f"{f}.json").exists():
            add(label, nf(f), "vs 15%: worse on all 3 shuffles")
    add("Crop 15% + corner copies", nf("newfolds_corner"), "Tie: better on 1 shuffle, worse on 2. Not adopted")
    if (RES / "newfolds_warm_rim.json").exists():
        add("Warm-colour map (red + orange + yellow rims) instead of redness", nf("newfolds_warm_rim"),
            "Worse on 2 shuffles; yellow-rim signs not helped. Not adopted")
    if (RES / "newfolds_digit_anchor.json").exists():
        add("20 vs 30: extra digit reader aligned on the shared '0'", nf("newfolds_digit_anchor"),
            "<b>Better on all 3 shuffles</b> (fixes 9-10, breaks 3 per shuffle). Passes the rule; not yet in the pipeline")
    L = json.loads((RES / "newfolds_locate.json").read_text())
    add("Crop 15% + sign-locating fix (normal photos)", [s["normal_fixB"]["confusion_matrix"] for s in L["shuffles"]],
        f"Fix fires on {L['gate']['normal_fires']} normal photos: answers unchanged")
    add("Sign pushed into a corner: plain", [s["corner"]["confusion_matrix"] for s in L["shuffles"]], "Synthetic corner copies of the fold photos")
    add("Sign pushed into a corner: with the fix", [s["corner_fixB"]["confusion_matrix"] for s in L["shuffles"]], "Corner Speed 20: 0% -> 33%")
    add("Sign pushed into a corner: read at the true position", [s["oracle"]["confusion_matrix"] for s in L["shuffles"]],
        "Upper limit if the sign were always found")

    rows.append(section("C. Idea 1, off-centre signs (old split, 1 shuffle; 5,550 fold photos)"))
    lab = {"c15_none": "Crop 15%, no corner copies (today)", "c15_corner": "Crop 15% + corner copies",
           "c08_none": "Crop 8%", "c08_corner": "Crop 8% + corner copies", "c00_none": "Crop 0%",
           "c00_corner": "Crop 0% + corner copies", "c15_corner_replicate": "Crop 15% + corner copies, edge-repeat fill only",
           "c15_corner_mirror": "Crop 15% + corner copies, mirror fill only", "c15_corner_blur": "Crop 15% + corner copies, blur fill only"}
    for k, label in lab.items():
        r = json.loads((ABD / "Tests" / "offcentre" / "runs" / f"{k}.json").read_text())
        ext = np.mean([v["accuracy"] for k2, v in r["folds"].items() if k2.startswith("extreme/")])
        add(label, [r["folds"]["normal"]["confusion_matrix"]], f"Sign pushed into a corner (old copies): {ext:.0%} read correctly")

    O = json.loads((RES / "outside_all.json").read_text())
    rows.append(section("D. Outside test: 2,250 GTSRB test photos (75 signs never trained on); model trained on all 6,960 photos"))
    order = ["clean", "damaged"] + [f"by_kind/{k}_{s}" for k in ("polygon", "disc", "rain") for s in ("medium", "high", "extreme")] \
        + [f"corner/{c}/{s}" for c in ("corner_mild", "corner_strong") for s in ("clean", "damaged")]
    names = {"clean": "Clean photos", "damaged": "Teacher-style damage, 1 per photo (medium + high)"}
    for k in order:
        if k not in O["sets"]:
            continue
        v = O["sets"][k]
        nm = names.get(k, k.replace("by_kind/", "").replace("corner/", "").replace("_", " ").replace("/", ", "))
        if k.startswith("corner"):
            add(nm + ": plain", [v["plain"]])
            add(nm + ": with the fix", [v["with_fix"]], f"Fix fires on {v['gate_fires']} photos")
        else:
            add(nm, [v["plain"]], "")
    allcm = np.sum([np.array(v["plain"]) for v in O["sets"].values()], axis=0).tolist()
    add("<b>ALL outside sets at once</b> (every folder above, current pipeline, no fix)", [allcm],
        f"{len(O['sets'])} sets pooled: clean, damaged, 9 damage kinds x strengths, 4 cornered")

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
body{{font-family:'Segoe UI',Arial,sans-serif;margin:28px;color:#1d1d1d;font-size:11px}}
h1{{font-size:24px;margin:0 0 8px}} p{{margin:4px 0}} .box{{background:#eef3fa;border-left:4px solid #1f3864;padding:8px 12px;margin:10px 0}}
table{{border-collapse:collapse;width:100%;margin-top:10px}} th{{background:#1f3864;color:#fff;text-align:left;padding:6px;font-size:10.5px}}
td{{border:1px solid #c8c8c8;padding:5px;vertical-align:top}} tr.sec td{{background:#dfe8f3;font-weight:bold}} td.cls{{font-size:9.5px}}
</style></head><body><h1>Results: every run</h1>
<p>Mistakes are wrong photos. Rows with three values are the 3 shuffles of the new split (0 / 1 / 2); per-class mistakes are then the average per shuffle.</p>
<p>Rule: a change is adopted only if it has fewer mistakes on all 3 shuffles. The new locked test has not been opened. The outside test only reports; it never chooses.</p>
<div class=box><b>Weighted F1 and macro F1</b> (both 0 to 1, higher is better)<br>
For each sign: precision = share of its answers that were right; recall = share of its photos recognised; F1 = 2 x precision x recall / (precision + recall).<br>
<b>Weighted F1</b> averages the 5 F1 values weighted by each sign's number of photos. It is <b>the grader's score</b>, so it is the one to maximise. Big classes (Speed 30) dominate it.<br>
<b>Macro F1</b> is the plain average of the 5 F1 values: every sign counts the same, so a weak rare sign (Speed 20) pulls it down clearly. It is the better <b>warning light</b> for Speed 20; it is not what is graded.</div>
<table><tr><th>#</th><th>Run</th><th>Photos tested</th><th>Mistakes (fewer = better)</th><th>Accuracy</th><th>Weighted F1</th><th>Macro F1</th>
<th>Mistakes per class</th><th>Speed 20 share of the mistakes</th><th>Speed 20 read correctly</th><th>Note / verdict</th></tr>
{''.join(rows)}</table></body></html>"""
    tmp = RES / "results_table.html"
    tmp.write_text(html, encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={ABD / 'results.pdf'}", tmp.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written", ABD / "results.pdf", f"{n} rows")


if __name__ == "__main__":
    main()
