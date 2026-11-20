"""
exploration_pdf.py - build Abdallah/Exploration.pdf from the result files in exploration/results/.

    py -3.13 -m exploration.exploration_pdf          (from Abdallah/; needs Microsoft Edge, like research/results_pdf.py)

Every number comes from a result file written by the scripts in this folder:
    fold_final.json        summary.py on all 43 splits (fold scores; what chose the winner)
    final_*.json           final_scores.py (21 tests + outside clean / damaged), after CHOICE.md
    pair_batch1/2.json     Speed 20/30 screen (10 splits)
    codex_s1_screen.json, codex_s1_extra.json   Codex's stage-1 screens
    nested_check.json      cross-fitted vs properly nested referee
    grouping_all.json      test-time grouping on all 43 splits
"""
import json
import pathlib
import subprocess

import numpy as np

from exploration import common as C

RES = C.RESULTS
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUT = C.ABD / "Exploration.pdf"


def j(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def table(head, rows, cls=""):
    h = "".join(f"<th>{x}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" if not isinstance(r, str) else r for r in rows)
    return f"<table class='{cls}'><tr>{h}</tr>{b}</table>"


def sec(t, n):
    return f"<tr class=sec><td colspan={n}>{t}</td></tr>"


CSS = """body{font-family:'Segoe UI',Arial,sans-serif;margin:28px;color:#1d1d1d;font-size:11px}
h1{font-size:24px;margin:0 0 8px} h2{font-size:15px;margin:18px 0 4px;color:#1f3864} p{margin:4px 0} ul{margin:4px 0 4px 18px;padding:0}
.box{background:#eef3fa;border-left:4px solid #1f3864;padding:8px 12px;margin:10px 0}
.warn{background:#fff6e5;border-left:4px solid #b26b00;padding:8px 12px;margin:10px 0}
table{border-collapse:collapse;width:100%;margin-top:8px} th{background:#1f3864;color:#fff;text-align:left;padding:6px;font-size:10.5px}
td{border:1px solid #c8c8c8;padding:5px;vertical-align:top} tr.sec td{background:#dfe8f3;font-weight:bold} tr.win td{background:#e7f4e4}
td.n{text-align:right} .small{font-size:9.5px;color:#444}"""


def build(names, labels, finals, grouping, notes):
    fold = j("fold_final.json")
    ids = [s["id"] for s in C.all_splits()]
    fam = {s["id"]: s["family"] for s in C.all_splits()}
    parts = []

    # ---- table 1: fold scores
    base = names[0]
    rows = []
    for p in names + ([k for k in fold if k.startswith("OFFICIAL")] if fold else []):
        per = fold[p]
        e = np.array([per[s]["err"] for s in ids])
        f = {x: np.mean([per[s]["err"] for s in ids if fam[s] == x]) for x in ("ali", "locked", "new")}
        d = [per[s]["err"] - fold[base][s]["err"] for s in ids]
        ec = sum(per[s]["err_clean"] for s in ids) / sum(per[s]["n_clean"] for s in ids) * 1000
        ed = sum(per[s]["err_dam"] for s in ids) / sum(per[s]["n_dam"] for s in ids) * 1000
        lab = labels.get(p, p)
        r = [lab, f"<b>{e.mean():.2f}</b>", f"{f['ali']:.2f}", f"{f['locked']:.2f}", f"{f['new']:.2f}",
             f"{sum(x < 0 for x in d)} / {sum(x > 0 for x in d)}", f"{np.mean([per[s]['wf1'] for s in ids]):.4f}",
             f"{ec:.2f}", f"{ed:.2f}", f"{np.mean([per[s]['s20'] for s in ids]):.1%}"]
        rows.append(r)
    parts.append("<h2>1. Fold scores on all 43 splits (this chose the winner)</h2>"
                 "<p>Mistakes = wrong photos per split, each photo answered by the fold model that never saw its sign "
                 "(5,910 photos per Ali split, 5,550 per locked / new split). Lower is better.</p>")
    parts.append(table(["Pipeline", "Mean mistakes per split", "Ali (10)", "Locked (3)", "New (30)",
                        "Splits better / worse than today", "Mean weighted F1", "Clean photos: mistakes per 1,000",
                        "Damaged photos: per 1,000", "Speed 20 read correctly"], rows))

    # ---- table 2: tests + outside
    if finals:
        rows = []
        for p, rep in finals.items():
            for suffix, tag in (("", ""), ("_grouped", " + grouping")):
                if suffix and p not in grouping:
                    continue
                t = [(r["test_pred" + suffix], r[f"outside_clean{suffix}"], r[f"outside_damaged{suffix}"]) for r in rep["tests"].values()]
                rows.append([labels.get(p, p) + tag] + finals_cols(t))
        parts.append("<h2>2. Tests and outside test (scored once, after CHOICE.md)</h2>"
                     "<p>21 test models (one per test; each trained on all of its split's other signs). Outside = 2,250 GTSRB test "
                     "photos of our 5 classes from 75 signs we never had, clean and with teacher-style damage; every test model "
                     "answers them, the numbers are the average over the 21 models.</p>")
        parts.append(table(["Pipeline", "Test: mean mistakes", "Test: mean weighted F1", "Outside clean: mean mistakes",
                            "Outside clean: weighted F1", "Outside damaged: mean mistakes", "Outside damaged: weighted F1"], rows))
    parts.extend(notes)
    return parts


_OUT_Y = {}


def outside_labels(kind):
    if kind not in _OUT_Y:
        files = sorted((C.ABD / "images" / "outside_tests" / kind).rglob("*.png"))
        _OUT_Y[kind] = np.array([int(p.parent.name) for p in files])
    return _OUT_Y[kind]


def finals_cols(t):
    _, y, _, _ = C.photos()
    te = [(np.sum((np.array(a) >= 0) & (np.array(a) != y)), C.weighted_f1(y[np.array(a) >= 0], np.array(a)[np.array(a) >= 0])) for a, _, _ in t]
    oc = [(np.sum(np.array(b) != outside_labels("clean")), C.weighted_f1(outside_labels("clean"), np.array(b))) for _, b, _ in t]
    od = [(np.sum(np.array(c) != outside_labels("damaged")), C.weighted_f1(outside_labels("damaged"), np.array(c))) for _, _, c in t]
    m = lambda v, i: np.mean([x[i] for x in v])
    return [f"{m(te, 0):.2f}", f"{m(te, 1):.4f}", f"{m(oc, 0):.2f}", f"{m(oc, 1):.4f}", f"{m(od, 0):.2f}", f"{m(od, 1):.4f}"]


def write(parts, title_html):
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{title_html}{''.join(parts)}</body></html>"
    tmp = RES / "exploration_report.html"
    tmp.write_text(html, encoding="utf-8")
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT}",
                    tmp.resolve().as_uri()], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written", OUT)


# ============================================================================= report content
OPINION_NAMES = {
    "s1pair": "stage 1's own 20-vs-30 score", "digit": "today's digit reader", "anchor": "zero-aligned digit reader",
    "templates": "digit templates (aligned, occlusion-tolerant)", "selfref": "left digit vs the sign's own zero",
    "anchor_lr": "aligned digit, linear model", "anchor_knn": "aligned digit, 15 nearest neighbours",
    "patchvote": "aligned digit, median of 12 patch votes", "dsift_left": "aligned digit, dense SIFT",
    "gabor_left": "aligned digit, Gabor filters", "struct": "aligned digit, zones + stroke crossings (OCR style)",
    "lbpleft": "aligned digit, LBP texture", "blackhat": "black-hat (thin dark strokes) HOG of the whole sign",
    "digit80": "digit reader at 80 px zoom", "leftmc": "left digit at 3 crops in one vector",
    "digit_lr": "digit reader, linear model", "digit_bag": "5 digit readers on random 70% of signs, averaged",
    "codex_whiten_pair": "whitened colour-HOG reader (Codex)",
}
S1_NAMES = {
    "base": "Today's stage 1 (gray + redness signed HOG, LBP, PCA 192, RBF SVM)",
    "codex_phog": "HOG pyramid (PHOG)", "codex_colorhog": "colour HOG (max gradient over B, G, R) + red HOG + LBP",
    "codex_family": "router: colour/shape family first, then a 3-class red-sign SVM",
    "codex_resolution": "size-gated blend of a normal and a small-photo SVM", "codex_cohog": "co-occurrence HOG (CoHOG)",
    "codex_radial": "gradient histograms in polar sectors", "codex_dct": "local DCT tiles (luminance + redness)",
    "codex_vlad": "dense RootSIFT + VLAD with a spatial grid", "codex_chi2": "chi-square kernel (Nystroem) + linear SVM on PHOG",
    "codex_whiten": "within-class whitening before the RBF SVM", "codex_prototype": "nearest-sign prototypes per class",
    "codex_patches": "trimmed vote of 5 overlapping patch SVMs", "codex_morph": "directional black-hat / top-hat responses",
    "codex_ring": "guarded red-ring alignment (re-centre / re-scale from the red rim), PCA 144",
}


def pipeline_label(key):
    s1, _, rest = key.partition(":")
    main_, _, truck = rest.partition("|")
    st = {"base_mc": "today's stage 1", "ring_mc": "ring-aligned stage 1", "ring_anc_mc": "ring-aligned stage 1 + digit block"}.get(s1, s1)
    ops = [o for o in main_.split("+") if o]
    ref = "today's referee" if ops == ["digit"] else "referee: " + " + ".join(OPINION_NAMES.get(o, o) for o in ops)
    extra = " + 30-vs-trucks referee" if truck else ""
    return f"{st}; {ref}{extra}"


def tried_tables():
    out = []
    pa = j("pair_all.json")
    if pa:
        base = sum(v["err"] for v in pa["s1pair+digit"].values())
        rows = []
        for k, v in pa.items():
            tot = sum(x["err"] for x in v.values())
            ops = k.rstrip("*").split("+")
            name = " + ".join(OPINION_NAMES.get(o, o) for o in ops) + (" (+ photo size in the referee)" if k.endswith("*") else "")
            better = sum(v[s]["err"] < pa["s1pair+digit"][s]["err"] for s in v)
            worse = sum(v[s]["err"] > pa["s1pair+digit"][s]["err"] for s in v)
            rows.append([name, f"<b>{tot}</b>", f"{(tot - base) / base:+.0%}", f"{better} / {worse}",
                         str(sum(x['e20'] for x in v.values())), str(sum(x['e30'] for x in v.values()))])
        out.append("<h2>5. Everything tried: Speed 20 vs 30 readers (screen, 10 splits)</h2>"
                   "<p>Each reader gives one score per photo; a logistic referee weighs them. Only true Speed 20/30 photos are "
                   "counted (about 1,900-2,100 per split, 10 splits). First row = today's referee.</p>")
        out.append(table(["Referee inputs", "Mistakes (10 splits)", "vs today", "Splits better / worse", "20 read as 30",
                          "30 read as 20"], rows))
    cs, ce = j("codex_s1_screen.json"), j("codex_s1_extra.json")
    if cs:
        ids4 = list(next(iter(cs.values())).keys())
        b = cs["base"]
        rows = []
        for k, v in cs.items():
            rows.append([S1_NAMES.get(k, k), str(sum(x["errors"] for x in v.values())), str(sum(x["outside"] for x in v.values())),
                         f"<b>{sum(x['approx_full'] for x in v.values())}</b>",
                         f"{sum(v[s]['approx_full'] < b[s]['approx_full'] for s in ids4)} / {sum(v[s]['approx_full'] > b[s]['approx_full'] for s in ids4)}",
                         ("6 more splits: " + str(sum(x['approx_full'] for x in ce[k].values())) + " vs " +
                          str(sum(x['approx_full'] for x in ce['base'].values()))) if ce and k in ce and k != "base" else ""])
        out.append("<h2>6. Everything tried: stage-1 redesigns (Codex, screen on 4 splits, light recipe)</h2>"
                   "<p>Stage 1 alone, without the 12%/18% crop copies. 'Approx. full' = stage-1 mistakes the referee cannot "
                   "repair + Speed 20/30 mistakes after today's referee.</p>")
        out.append(table(["Stage-1 design", "Stage-1 mistakes", "Mistakes the referee cannot repair", "Approx. full pipeline",
                          "Splits better / worse", "Extra check"], rows))
    return out


def clean_flags():
    import csv
    _, _, _, names = C.photos()
    lab = {r["file_name"]: r["clean"] == "1" for r in csv.DictReader(open(C.ABD / "research" / "results" / "defect_labels.csv", encoding="utf-8"))}
    return np.array([lab[n] for n in names])


def final_rows(finals, labels, winner):
    _, y, _, _ = C.photos()
    clean = clean_flags()
    oc, od = outside_labels("clean"), outside_labels("damaged")
    rows, nums = [], {}
    for p, rep in finals.items():
        for suffix in ("", "_grouped"):
            te, tc, td, nc, nd = [], 0, 0, 0, 0
            o1, o2 = [], []
            for r in rep["tests"].values():
                a = np.array(r["test_pred" + suffix])
                m = a >= 0
                te.append((int(np.sum(a[m] != y[m])), C.weighted_f1(y[m], a[m])))
                tc += int(np.sum(m & clean & (a != y)))
                nc += int(np.sum(m & clean))
                td += int(np.sum(m & ~clean & (a != y)))
                nd += int(np.sum(m & ~clean))
                b = np.array(r["outside_clean" + suffix])
                c = np.array(r["outside_damaged" + suffix])
                o1.append((int(np.sum(b != oc)), C.weighted_f1(oc, b)))
                o2.append((int(np.sum(c != od)), C.weighted_f1(od, c)))

            def mm(v, i):
                return float(np.mean([x[i] for x in v]))

            n = dict(test=mm(te, 0), test_f1=mm(te, 1), test_clean=tc / nc * 1000, test_dam=td / nd * 1000,
                     oc=mm(o1, 0), oc_f1=mm(o1, 1), od=mm(o2, 0), od_f1=mm(o2, 1))
            nums[(p, suffix)] = n
            lab = labels.get(p, p) + (" <i>+ test-time grouping</i>" if suffix else "")
            row = [lab, f"<b>{n['test']:.2f}</b>", f"{n['test_f1']:.4f}", f"{n['test_clean']:.2f}", f"{n['test_dam']:.2f}",
                   f"<b>{n['oc']:.2f}</b> ({1 - n['oc'] / 2250:.2%})", f"{n['oc_f1']:.4f}",
                   f"<b>{n['od']:.2f}</b> ({1 - n['od'] / 2250:.2%})", f"{n['od_f1']:.4f}"]
            cls = " class=win" if (p == winner and not suffix) else ""
            rows.append(f"<tr{cls}>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
    return rows, nums


def official_agreement():
    p = C.ABD / "comparison" / "results" / "abdallah_runs.json"
    if not p.exists():
        return ""
    from exploration import full_eval as FE
    rep = json.loads(p.read_text(encoding="utf-8"))
    _, y, _, _ = C.photos()
    to = tm = diff = n = 0
    for sid, r in rep["splits"].items():
        off = np.array(r["fold_pred"])
        mine = FE.predict_split("base_mc", ["digit"], sid)
        m = off >= 0
        to += int(np.sum(off[m] != y[m]))
        tm += int(np.sum(mine[m] != y[m]))
        diff += int(np.sum(off[m] != mine[m]))
        n += 1
    return f"{n} splits finished there: {to} official vs {tm} in-run mistakes; {diff} photos answered differently"


WINNER_TABLE = [
    ["Stage 1", "crop 15% -> 48 px -> gray + redness signed HOG, LBP -> PCA 192 -> RBF SVM",
     "<b>same, after a guarded red-ring alignment</b>: if the red rim fits a plausible ellipse near the centre, the photo is "
     "moved and scaled half-way toward a centred circle (otherwise it is left as it is)"],
    ["20 vs 30 referee", "stage 1's own score + digit reader, weighed by a logistic model",
     "<b>+ zero-aligned digit reader</b> (finds the '0' shared by 20 and 30 by template matching on dark strokes, then reads "
     "the digit to its left at the same scale) <b>+ digit templates</b> (that aligned digit compared with one template per "
     "training sign, ignoring the 2 worst-matching tiles, so an occluder cannot decide)"],
    ["Models in the file", "2 SVMs + referee", "3 SVMs + templates + referee"],
]


def main():
    ch = j("choice.json")
    assert ch, "write CHOICE.md / choice.json first"
    fold = j("fold_final.json")
    ids = [s["id"] for s in C.all_splits()]
    fam = {s["id"]: s["family"] for s in C.all_splits()}
    base, winner = ch["baseline"], ch["winner"]
    labels = {k: pipeline_label(k) for k in ch["fold_rows"]}
    labels[base] = "TODAY'S PIPELINE (baseline): today's stage 1; today's referee"
    order = [base] + ch["finalists"] + [k for k in ch["fold_rows"] if k not in ch["finalists"] and k != base]
    finals = {}
    for p in [base] + ch["finalists"]:
        r = j("final_" + p.replace(":", "__").replace("+", "-").replace("|", "__trucks_") + ".json")
        if r:
            finals[p] = r
    mean = {p: np.mean([fold[p][s]["err"] for s in ids]) for p in order}

    # ---- 1. fold table
    rows = []
    for p in order:
        per = fold[p]
        e = np.array([per[s]["err"] for s in ids])
        f = {x: np.mean([per[s]["err"] for s in ids if fam[s] == x]) for x in ("ali", "locked", "new")}
        d = [per[s]["err"] - fold[base][s]["err"] for s in ids]
        ec = sum(per[s]["err_clean"] for s in ids) / sum(per[s]["n_clean"] for s in ids) * 1000
        ed = sum(per[s]["err_dam"] for s in ids) / sum(per[s]["n_dam"] for s in ids) * 1000
        row = [labels[p], f"<b>{e.mean():.2f}</b>", f"{(e.mean() - mean[base]) / mean[base]:+.0%}" if p != base else "-",
               f"{f['ali']:.2f}", f"{f['locked']:.2f}", f"{f['new']:.2f}",
               f"{sum(x < 0 for x in d)} / {sum(x > 0 for x in d)}" if p != base else "-",
               f"{np.mean([per[s]['wf1'] for s in ids]):.4f}", f"{ec:.2f}", f"{ed:.2f}",
               f"{np.mean([per[s]['s20'] for s in ids]):.1%}"]
        cls = " class=win" if p == winner else ""
        rows.append(f"<tr{cls}>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>")
        if p == ch["finalists"][-1]:
            rows.append(sec("Other candidates run on all 43 splits (not finalists)", 11))
    rows.insert(1, sec("Finalists (CHOICE.md)", 11))
    parts = ["<h2>1. Fold scores on all 43 splits (this, and only this, chose the winner)</h2>"
             "<p>Mistakes = wrong photos per split; each photo is answered by the fold model that never saw its sign "
             "(5,910 photos per Ali split, 5,550 per locked / new split). Clean / damaged = the photo's damage label "
             "(research/results/defect_labels.csv: 1,629 clean, 5,331 damaged photos). Speed 20 = share of Speed 20 photos read "
             "correctly (mean over splits).</p>",
             table(["Pipeline", "Mean mistakes per split", "vs today", "Ali (10 splits)", "Locked (3)", "New (30)",
                    "Splits better / worse than today", "Mean weighted F1", "Clean photos: mistakes per 1,000",
                    "Damaged photos: per 1,000", "Speed 20 read correctly"], rows)]

    # ---- 2. tests + outside
    nums = {}
    if finals:
        frows, nums = final_rows(finals, labels, winner)
        parts += ["<h2>2. Tests and outside test (each scored once, after CHOICE.md)</h2>"
                  "<p>Test = 21 test models (Ali's 10 tests, the locked test, 10 new tests), each trained on all of its split's "
                  "other signs and scored on its test signs (1,050 or 1,410 photos). Outside = 2,250 GTSRB test photos of our 5 "
                  "classes from 75 signs we never had, clean and with teacher-style damage; each of the 21 test models answers "
                  "them, and the numbers are averages over the 21 models. Rows in italics add test-time grouping (section 3).</p>",
                  table(["Pipeline", "Test: mean mistakes", "Test: weighted F1", "Test clean photos: per 1,000",
                         "Test damaged photos: per 1,000", "Outside clean: mean mistakes (accuracy)", "Outside clean: weighted F1",
                         "Outside damaged: mean mistakes (accuracy)", "Outside damaged: weighted F1"], frows)]

    # ---- 3. grouping
    g = j("grouping_ring_mc__digit-anchor-templates.json")
    if g:
        rows = [["all 30 (whole sequence)" if k == "30" else f"{k} of 30", f"{v['before'] / 43:.2f}",
                 f"<b>{v['after'] / 43:.2f}</b>", f"{(v['after'] - v['before']) / max(v['before'], 1):+.0%}",
                 str(v["fixed"]), str(v["broken"])] for k, v in g.items()]
        parts += ["<h2>3. Add-on: test-time grouping (only helps if the test holds many photos of each sign)</h2>"
                  "<p>Photos are compared with each other (stage-1 features, compressed on the test photos themselves, no labels). "
                  "A photo whose 20/30 answer is unsure (referee certainty below 0.8) takes the answer of its 5 nearest photos when "
                  "they agree (more than 70% of their certainty-weighted vote) and have the same coarse family and a similar size. "
                  "Confident photos never change. Settings fixed on 2 splits before this run. Fold photos of the winner, all 43 "
                  "splits; the test is thinned to r random photos per sign to imitate a test with fewer photos of each sign.</p>",
                  table(["Photos per sign in the test", "Mistakes per split without", "with grouping", "Change",
                         "Fixed (all splits)", "Broken (all splits)"], rows),
                  "<div class=warn><b>Use only if the hidden test keeps whole sequences.</b> With all 30 photos of a sign it "
                  "removes about a quarter of the mistakes; with 10 it barely helps; with 5 or fewer it makes things worse. The "
                  "2,250 GTSRB test photos (outside test) are whole sequences of 30, so section 2 shows the favourable case.</div>"]

    # ---- 4. cost
    cost = j("cost.json") or {}
    if cost:
        b, w = cost.get("base:digit", {}), cost.get("ring:digit+anchor+templates", {})
        parts += ["<h2>4. What the winner is, and what it costs</h2>", table(
            ["", "Today's pipeline", "Winner"],
            WINNER_TABLE + [
                ["Model size (xz, measured)", f"{b.get('mb', 0):.1f} MB", f"{w.get('mb', 0):.1f} MB"],
                ["Time per photo (one photo at a time, 1 thread, busy laptop)", f"{b.get('ms', 0):.1f} ms", f"{w.get('ms', 0):.1f} ms"],
                ["Extra code to explain in the lab", "-", "about 90 lines: ring fit (~25), zero finder + aligned digit (~45), templates (~20)"]])]

    parts += tried_tables()

    # ---- 7. checks
    nc = j("nested_check.json") or {}
    off = official_agreement()
    items = []
    if nc:
        items.append("<li><b>The referee shortcut is not a leak.</b> In these runs the referee for fold f learns from the other "
                     "folds' scores, made by models that did see fold f (flagged by Codex's review). A properly nested version (like "
                     "train.py: the referee learns only from models that saw neither fold f nor the photo's sign) gives equal or FEWER "
                     "mistakes on the 10 screening splits: " + "; ".join(
                         f"{k.replace('s1pair', 'stage-1 score')}: {v['cross_fitted']} vs nested {v['nested']}" for k, v in nc.items())
                     + ".</li>")
    if off:
        items.append(f"<li><b>The in-run baseline matches the official one</b> (main session's exact train.py run): {off}.</li>")
    items += [
        "<li><b>Memory-light recipe.</b> Scaler + PCA are computed in chunks with an exact / subspace-iteration solver instead of "
        "sklearn's randomized PCA. Every pipeline here, the baseline included, uses the same recipe, so comparisons are like for like.</li>",
        "<li><b>Splits are not independent.</b> All 43 re-split the same 232 signs (only 7 Speed 20 signs). The 10 screening splits are "
        "part of the 43 and the other 33 share signs with them. Choosing the best of several candidates on folds is mildly "
        "optimistic; the tests were scored once after CHOICE.md to check that.</li>",
        "<li><b>Codex's ring screen used PCA 144</b> (a second change). It was re-run with today's PCA 192 to isolate the ring "
        "alignment; only that version is in sections 1-2.</li>",
        "<li><b>What I saw before CHOICE.md:</b> a few of the baseline's own test scores in the main session's run log while checking "
        "its progress. No candidate had been scored on any test or the outside test. The earlier session's outside-test file for "
        "the zero-aligned reader was not opened.</li>",
        "<li><b>No neural networks</b> anywhere (course rule). Everything is classical: template matching, HOG, LBP, PCA, SVM, "
        "logistic regression, nearest neighbours.</li>",
    ]
    parts += ["<h2>7. Other ideas tried (not in the tables above)</h2><ul>"
              "<li><b>Grouping with chains of links on colour thumbnails</b> (first attempt): 1 in 40 links joined photos of different classes and "
              "chains merged whole groups; on 2 splits it took 90 mistakes to 272. Replaced by the safe local version of section 3.</li>"
              "<li><b>Colour thumbnails to find twins of a photo</b>: the nearest photo is from the same sign only ~80% of the time and "
              "from another class ~10% (drawn damage differs per photo); stage-1 features: ~84% and ~1%. Hence section 3 uses stage-1 features.</li>"
              "<li><b>Second referee for Speed 30 vs No trucks</b> (the commonest stage-1 mistake left, 4.6 per split, tiny glared photos): "
              "no gain on all 43 splits (rows with '30-vs-trucks referee' in section 1).</li>"
              "<li><b>Zero-aligned digit block inside stage 1</b>: a big help if today's referee is kept (36.4 -> 26.3), but none on top "
              "of the new referee (23.3 vs 22.5).</li>"
              "<li><b>Photo size as an extra referee input</b> (small photos fail ~10x as often): no gain (last row of section 5).</li>"
              "</ul>",
              "<h2>8. Checks and honest limits</h2><ul>" + "".join(items) + "</ul>"]

    # ---- answer box
    w = nums.get((winner, ""), {})
    b0 = nums.get((base, ""), {})
    wg = nums.get((winner, "_grouped"), {})
    s20b = np.mean([fold[base][s]["s20"] for s in ids])
    s20w = np.mean([fold[winner][s]["s20"] for s in ids])
    ans = ["<div class=box><b>The answer</b><ul>",
           f"<li><b>Winner (chosen on fold scores only, before any test score):</b> {labels[winner]}.</li>",
           f"<li><b>Folds, 43 splits:</b> {mean[base]:.1f} -> <b>{mean[winner]:.1f}</b> mistakes per split "
           f"({(mean[winner] - mean[base]) / mean[base]:+.0%}), better on {ch['better'][winner]} of 43 splits. Most of the gain is "
           f"Speed 20 vs 30: Speed 20 read correctly {s20b:.0%} -> {s20w:.0%}.</li>"]
    if w and b0:
        ans += [f"<li><b>Tests (21, scored once afterwards):</b> {b0['test']:.2f} -> <b>{w['test']:.2f}</b> mistakes per test "
                f"(weighted F1 {b0['test_f1']:.4f} -> {w['test_f1']:.4f}).</li>",
                f"<li><b>Outside test, 2,250 photos:</b> clean {b0['oc']:.1f} -> <b>{w['oc']:.1f}</b> mistakes; damaged "
                f"{b0['od']:.1f} -> <b>{w['od']:.1f}</b> (weighted F1 {b0['od_f1']:.4f} -> {w['od_f1']:.4f}).</li>"]
    if cost:
        ans += [f"<li><b>Cost:</b> model {cost['base:digit']['mb']:.1f} -> {cost['ring:digit+anchor+templates']['mb']:.1f} MB; "
                f"time per photo about x2 ({cost['base:digit']['ms']:.1f} -> {cost['ring:digit+anchor+templates']['ms']:.1f} ms on a "
                "busy laptop). Same structure as today: one alignment step and two extra readers, no redesign.</li>"]
    if wg and w:
        ans += [f"<li><b>Optional add-on, test-time grouping:</b> outside damaged {w['od']:.1f} -> {wg['od']:.1f} mistakes; only safe "
                "if the hidden test keeps whole sequences of the same sign (section 3).</li>"]
    ans += ["<li><b>Fundamentally different designs</b> (14 stage-1 redesigns by Codex, about 20 Speed 20/30 readers) did not beat "
            "today's design; the gains come from reading the digit relative to the '0' and from aligning on the red ring.</li></ul></div>",
            "<p class=small>Rule (exploration/RULE.md, written before the last candidates were scored): fold scores only; fewest mean "
            "mistakes; a simpler candidate within 0.5 mistakes per split is preferred; finalists frozen in exploration/CHOICE.md "
            f"({ch['written']}) before any test or outside score. Code and results: Abdallah/exploration/.</p>"]
    write(parts, "<h1>Exploration: is there a better pipeline than today's?</h1>" + "".join(ans))


if __name__ == "__main__":
    main()
