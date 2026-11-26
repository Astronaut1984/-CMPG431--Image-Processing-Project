"""
report.py - build Abdallah/Techniques/Techniques.pdf from the screening and full-pipeline result files.

    py -3.13 -m Techniques.report            (from Abdallah/; needs Microsoft Edge for the PDF)

Style, metric definitions and table helpers are reused from comparison/report_pdf.py (Comparison.pdf).
Every number is computed here from per-photo predictions.
"""
import csv
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from comparison import common as C  # noqa: E402
from comparison.report_pdf import CSS, EDGE, HEAD, METRIC_BOX, CLS, avg, cmat, sc, sec, tr_avg  # noqa: E402
from Techniques.choose import fold_table  # noqa: E402
from Techniques.screen import SPLITS  # noqa: E402

FULL = HERE / "results" / "full"
SCREEN = HERE / "results" / "screen"
TEST_ID = {"ali_08": "ali_08", "locked_s2": "locked", "new04_s0": "new04", "new06_s0": "new06", "new08_s0": "new08"}
LABEL = {"shipped": "Shipped (Comparison.pdf winner)"}


def load(name):
    return json.loads((FULL / f"{name}.json").read_text())


def units(run, y, clean, oy):
    out = {k: {} for k in ("folds", "folds_clean", "folds_damaged", "test", "test_clean", "test_damaged",
                           "outside_clean", "outside_damaged")}
    for sid, r in run["splits"].items():
        p, fo = np.array(r["fold_pred"]), np.array(r["fold_of_photo"])
        m = fo > 0
        out["folds"][sid] = cmat(y[m], p[m])
        out["folds_clean"][sid] = cmat(y[m & clean], p[m & clean])
        out["folds_damaged"][sid] = cmat(y[m & ~clean], p[m & ~clean])
    for sid, r in run.get("tests", {}).items():
        p = np.array(r["test_pred"])
        m = p >= 0
        out["test"][sid] = cmat(y[m], p[m])
        out["test_clean"][sid] = cmat(y[m & clean], p[m & clean])
        out["test_damaged"][sid] = cmat(y[m & ~clean], p[m & ~clean])
        for kind in ("clean", "damaged"):
            out[f"outside_{kind}"][sid] = cmat(oy[kind], np.array(r[f"outside_{kind}"]))
    return out


def screen_rows(kind=None, names=None):
    rows = [json.loads(p.read_text()) for p in SCREEN.glob("*.json")]
    return [r for r in rows if (kind is None or r["kind"] == kind) and (names is None or r["name"] in names)]


def spec_txt(s):
    t = s[0]
    if t == "svm":
        return f"{'RBF' if s[4] == 'rbf' else 'poly'} SVM, PCA {s[1]}, C {s[2]}, gamma x{s[3]}"
    if t in ("logreg", "linsvm"):
        return f"{'logistic' if t == 'logreg' else 'linear SVM'}, PCA {s[1]}, C {s[2]}"
    if t == "knn":
        return f"k-NN k={s[2]}, PCA {s[1]}"
    if t == "lda_knn":
        return f"shrinkage LDA then {s[2]}-NN, PCA {s[1]}"
    if t == "lda":
        return f"shrinkage LDA ({s[2]}), PCA {s[1]}"
    if t == "mlp":
        return f"MLP {tuple(s[2])}, alpha {s[3]}, PCA {s[1]}"
    if t in ("rf", "et"):
        return f"{'random forest' if t == 'rf' else 'extra trees'} {s[2]} trees, max features {s[3]}, no PCA"
    if t == "cat":
        return f"CatBoost {s[2]} trees, depth {s[3]}, rate {s[4]}, PCA {s[1]}"
    return str(s)


FAMILY = {"svm": "RBF SVM", "poly": "Polynomial SVM", "logreg": "Logistic regression", "linsvm": "Linear SVM",
          "knn": "k-nearest neighbours", "lda_knn": "Shrinkage LDA + k-NN", "lda": "Shrinkage LDA", "mlp": "Small neural net (MLP)",
          "rf": "Random forest", "et": "Extra trees", "cat": "CatBoost (gradient boosting)"}


def fam_of(s):
    return "poly" if s[0] == "svm" and s[4] == "poly" else s[0]


def best_of(rows, key=lambda r: (r["outside_mean"], r["errors_mean"])):
    return min(rows, key=key)


def default_of(rows):
    d = [r for r in rows if r["spec"] == ["svm", 192, 10, 1, "rbf"]]
    return d[0] if d else None


def clf_table():
    rows = screen_rows("s1", {"base"})
    out, fams = [], {}
    for r in rows:
        fams.setdefault(fam_of(r["spec"]), []).append(r)
    for f, rs in sorted(fams.items(), key=lambda kv: best_of(kv[1])["outside_mean"]):
        b = best_of(rs)
        bt = min(rs, key=lambda r: r["errors_mean"])
        out.append(f"<tr><td>{FAMILY[f]}</td><td>{len(rs)}</td><td>{spec_txt(b['spec'])}</td><td><b>{b['outside_mean']:.1f}</b></td>"
                   f"<td>{b['errors_mean']:.1f}</td><td>{bt['errors_mean']:.1f} ({spec_txt(bt['spec'])})</td></tr>")
    return ("<table><tr><th>Classifier family</th><th>Settings tried</th><th>Best setting (by mistakes that matter)</th>"
            "<th>Mistakes that matter, per split</th><th>All 5-class mistakes</th><th>Fewest 5-class mistakes of the family</th></tr>"
            + "".join(out) + "</table>")


GROUPS = [("Crop and size", ["base", "crop0.1", "crop0.12", "crop0.18", "crop0.2", "size40", "size56", "size64"]),
          ("Contrast", ["contrast_none", "contrast_clahe:2:4", "contrast_clahe:1:8", "contrast_clahe:4:4", "contrast_stretch", "contrast_eqclahe"]),
          ("Denoise / sharpen / align", ["denoise_median", "denoise_bilateral", "denoise_gauss", "denoise_unsharp", "align_red", "ring_aligned"]),
          ("HOG settings", ["hog_cell6", "hog_cell12", "hog_bins12s", "hog_bins9u"]),
          ("Colour channel for the 2nd HOG", ["red_to_sat", "red_to_laba", "plus_blue"]),
          ("Texture", ["no_lbp", "lbp_r1", "lbp_r3", "lbp_g6", "lbp_multi", "ltp_t2", "ltp_t5", "ltp_t10"]),
          ("Added blocks", ["plus_blackhat", "plus_chist_hsv2", "plus_chist_hsv4", "plus_chist_lab3", "plus_gabor_2x4g4", "plus_gabor_3x8g4",
                            "plus_gabor_3x6g6", "plus_hu", "plus_zernike10", "plus_thumb12", "plus_redthumb12", "plus_proj16"]),
          ("Other descriptors (replace everything)", ["phog", "cohog"]),
          ("Round 3: combinations", None)]
NICE = {"base": "today's stage 1 (15% crop, 48 px, equalise, signed HOG gray + redness, LBP)", "crop0.1": "crop 10%", "crop0.12": "crop 12%",
        "crop0.18": "crop 18%", "crop0.2": "crop 20%", "size40": "40 px", "size56": "56 px", "size64": "64 px",
        "contrast_none": "no contrast fix", "contrast_clahe:2:4": "CLAHE clip 2, 4x4 tiles (instead of equalise)",
        "contrast_clahe:1:8": "CLAHE clip 1, 8x8 tiles (instead of equalise)", "contrast_clahe:4:4": "CLAHE clip 4, 4x4 tiles",
        "contrast_stretch": "2-98% contrast stretch", "contrast_eqclahe": "equalise, then CLAHE 4x4",
        "denoise_median": "median 3x3", "denoise_bilateral": "bilateral", "denoise_gauss": "Gaussian blur 3x3", "denoise_unsharp": "unsharp mask",
        "align_red": "shift so the red centre is in the middle", "ring_aligned": "ring alignment (exploration round: fitted ellipse of the red ring)",
        "hog_cell6": "6 px cells", "hog_cell12": "12 px cells", "hog_bins12s": "12 signed bins", "hog_bins9u": "9 unsigned bins",
        "red_to_sat": "saturation instead of redness", "red_to_laba": "Lab a* instead of redness", "plus_blue": "+ blueness HOG",
        "no_lbp": "no LBP", "lbp_r1": "LBP radius 1", "lbp_r3": "LBP radius 3", "lbp_g6": "LBP 6x6 grid", "lbp_multi": "LBP radius 1+2+3",
        "ltp_t2": "LTP threshold 2 (instead of LBP)", "ltp_t5": "LTP threshold 5", "ltp_t10": "LTP threshold 10",
        "plus_blackhat": "+ black-hat HOG", "plus_chist_hsv2": "+ HSV histogram 2x2", "plus_chist_hsv4": "+ HSV histogram 4x4",
        "plus_chist_lab3": "+ Lab histogram 3x3", "plus_gabor_2x4g4": "+ Gabor 2 scales x 4 angles", "plus_gabor_3x8g4": "+ Gabor 3 x 8",
        "plus_gabor_3x6g6": "+ Gabor 3 x 6, 6x6 grid", "plus_hu": "+ Hu moments (red mask, ink mask)", "plus_zernike10": "+ Zernike moments (order 10)",
        "plus_thumb12": "+ 12x12 gray thumbnail", "plus_redthumb12": "+ 12x12 redness thumbnail", "plus_proj16": "+ row/column projections",
        "phog": "pyramid HOG (gray + red)", "cohog": "co-occurrence HOG",
        "c_eqclahe": "equalise + CLAHE 4x4 (wider grid)", "c_eqclahe:1:4": "equalise + CLAHE clip 1, 4x4", "c_eqclahe:1:8": "<b>equalise + CLAHE clip 1, 8x8</b>",
        "c_eqclahe:2:8": "equalise + CLAHE clip 2, 8x8", "c_eqclahe:3:4": "equalise + CLAHE clip 3, 4x4", "c_clahe:1:8": "CLAHE 1, 8x8 (wider grid)",
        "c_clahe:1:4": "CLAHE 1, 4x4", "c_clahe:2:8": "CLAHE 2, 8x8", "c_eqclahe+ltp10": "eq+CLAHE, LTP 10 instead of LBP",
        "c_eqclahe+hu+zern": "eq+CLAHE + Hu + Zernike", "c_eqclahe+blackhat": "eq+CLAHE + black-hat HOG", "c_clahe18+hu+zern": "CLAHE 1,8x8 + Hu + Zernike",
        "c_eqclahe+ltp10+hu+zern": "eq+CLAHE, LTP 10 + Hu + Zernike", "c_eqclahe_crop18": "eq+CLAHE, crop 18%"}


def feat_table():
    rows = screen_rows("s1")
    by = {}
    for r in rows:
        if r["spec"][0] == "svm" and r["spec"][4] == "rbf" and r["name"] != "base+copies":
            by.setdefault(r["name"], []).append(r)
    base = best_of(by["base"])
    out = []
    for title, names in GROUPS:
        names = names or sorted([n for n in by if n.startswith("c_")], key=lambda n: best_of(by[n])["outside_mean"])
        out.append(sec(title, 6))
        for n in names:
            if n not in by:
                continue
            rs, b, d = by[n], best_of(by[n]), default_of(by[n])
            cls = " class=a" if b["outside_mean"] < base["outside_mean"] else ""
            dtxt = f"{d['outside_mean']:.1f} / {d['errors_mean']:.1f}" if d else "-"
            out.append(f"<tr><td>{NICE.get(n, n)}</td><td>{len(rs)}</td><td>{dtxt}</td><td{cls}><b>{b['outside_mean']:.1f}</b> / {b['errors_mean']:.1f}</td>"
                       f"<td>{spec_txt(b['spec'])}</td><td>{b['feat_dims']:,}</td></tr>")
    return ("<table><tr><th>Variant (everything else as today)</th><th>SVM settings tried</th><th>Default SVM: mistakes that matter / all</th>"
            "<th>Tuned: mistakes that matter / all</th><th>Best SVM setting</th><th>Numbers per photo</th></tr>" + "".join(out) + "</table>")


PAIRNICE = {"digit": "today's digit features", "anchor": "anchored left digit only", "blackhat": "black-hat HOG of the sign",
            "struct": "stroke structure", "lbpleft": "LBP of the left digit", "gaborleft": "Gabor of the left digit",
            "digit80": "digit features at 80 px", "s1": "stage-1 features", "digit+anchor": "<b>digit + anchored left digit</b>",
            "digit+blackhat": "digit + black-hat", "digit+anchor+blackhat": "digit + anchor + black-hat", "digit+anchor+struct": "digit + anchor + structure",
            "digit+s1": "digit + stage-1 features", "digit+lbpleft": "digit + left-digit LBP", "digit+anchor+lbpleft": "digit + anchor + left-digit LBP"}


def pair_table():
    rows = screen_rows("pair")
    by = {}
    for r in rows:
        by.setdefault(r["name"], []).append(r)
    out = []
    for n, rs in sorted(by.items(), key=lambda kv: min(r["errors_mean"] for r in kv[1])):
        b = min(rs, key=lambda r: r["errors_mean"])
        d = default_of(rs)
        out.append(f"<tr><td>{PAIRNICE.get(n, n)}</td><td>{len(rs)}</td><td>{d['errors_mean']:.1f}</td><td><b>{b['errors_mean']:.1f}</b></td>"
                   f"<td>{' / '.join(str(v['errors']) for v in b['splits'].values())}</td><td>{spec_txt(b['spec'])}</td><td>{b['feat_dims']:,}</td></tr>")
    return ("<table><tr><th>Specialist features</th><th>Settings tried</th><th>Default SVM: 20/30 mistakes per split</th><th>Tuned</th>"
            "<th>Tuned, per split</th><th>Best setting</th><th>Numbers per photo</th></tr>" + "".join(out) + "</table>")


def cm_html(cm, title):
    head = "".join(f"<th>{c}</th>" for c in CLS)
    body = "".join(f"<tr><td><b>{CLS[i]}</b></td>" + "".join(
        f"<td{' class=a' if i == j else ''}>{int(v) if v else ''}</td>" for j, v in enumerate(row)) + "</tr>" for i, row in enumerate(cm))
    return f"<td style='border:none;padding:0 6px 0 0;width:50%'><p><b>{title}</b></p><table><tr><th>true \\ answer</th>{head}</tr>{body}</table></td>"


def main():
    run0 = C.load_results(C.RESULTS / "abdallah_runs.json")
    y = np.array(run0["photos"]["labels"])
    lab = {r["file_name"]: r["clean"] == "1" for r in csv.DictReader(open(C.ABD / "research" / "results" / "defect_labels.csv", encoding="utf-8"))}
    clean = np.array([lab[n] for n in run0["photos"]["names"]])
    oy = {k: C.outside_files(k)[1] for k in ("clean", "damaged")}
    fin_txt = (HERE / "FINALISTS.md").read_text(encoding="utf-8")
    ft = fold_table()
    tested = [r["name"] for r in ft if load(r["name"]).get("tests") and len(load(r["name"])["tests"]) == 5]
    best = json.loads((HERE / "results" / "choice.json").read_text())["winner"]
    cfgs = {r["name"]: load(r["name"])["config"] for r in ft}
    U = {n: units(load(n), y, clean, oy) for n in tested}
    W, B = U["shipped"], U[best]

    # ---- headline table
    blocks = [("<b>Folds: 5 splits</b> (every pool photo once per split)", "folds"), ("<b>Tests: 5 split tests</b>", "test"),
              ("<b>Outside test, clean</b> (5 test models)", "outside_clean"), ("<b>Outside test, damaged</b> (5 test models)", "outside_damaged"),
              ("Folds, clean photos only", "folds_clean"), ("Folds, damaged photos only", "folds_damaged"),
              ("Tests, clean photos only", "test_clean"), ("Tests, damaged photos only", "test_damaged")]
    head_rows, verdict = [], []
    for title, key in blocks:
        ids = SPLITS
        a, b = avg([W[key][i] for i in ids]), avg([B[key][i] for i in ids])
        head_rows.append(sec(title))
        better = sum(sc(B[key][i])["err"] < sc(W[key][i])["err"] for i in ids)
        worse = sum(sc(B[key][i])["err"] > sc(W[key][i])["err"] for i in ids)
        head_rows.append(tr_avg("", LABEL["shipped"], a).replace("<tr><td></td>", "<tr><td>W</td>"))
        head_rows.append(tr_avg("", f"<b>Best found: {best}</b>", b, f"fewer mistakes on {better} of 5, more on {worse}")
                         .replace("<tr><td></td>", "<tr><td>B</td>").replace("<tr>", "<tr class=best>", 1))
        verdict.append((key, a, b, better, worse))
    V = {k: (a, b, bt, wo) for k, a, b, bt, wo in verdict}

    # ---- cost
    def cost(n):
        r = load(n)
        t = r["tests"].values()
        feat = np.mean([r.get(f"feature_seconds_per_photo_{k}", np.nan) for k in ("clean", "damaged")])
        return (np.mean([v["fit_seconds"] for v in t]), np.mean([v["predict_seconds_per_photo"] for v in t]) * 1000, feat * 1000,
                np.mean([v["model_bytes"] for v in t]) / 1e6, np.mean([v["seconds"] for v in r["splits"].values()]))
    cost_rows = "".join(f"<tr><td>{LABEL.get(n, n)}</td><td>{c[4] / 60:.1f} min</td><td>{c[0]:.0f} s</td><td>{c[2]:.2f} ms</td><td>{c[1]:.2f} ms</td>"
                        f"<td>{c[2] + c[1]:.2f} ms</td><td>{c[3]:.1f} MB</td></tr>" for n, c in ((n, cost(n)) for n in tested))

    # ---- confusions
    def total(Ux, key):
        return sum(Ux[key][i] for i in SPLITS)
    conf = "".join(f"<h2>Confusions: {lbl}</h2><table style='border:none'><tr>{cm_html(total(W, key), LABEL['shipped'])}{cm_html(total(B, key), 'Best found: ' + best)}</tr></table>"
                   for key, lbl in (("test", "the 5 split tests together"), ("outside_clean", "outside test, clean (5 models together)"),
                                    ("outside_damaged", "outside test, damaged (5 models together)")))

    # ---- candidates
    base_e = next(r for r in ft if r["name"] == "shipped")["errors"]
    cand_rows = []
    for r in ft:
        n = r["name"]
        tst = ""
        if n in U:
            t, oc, od = avg([U[n]["test"][i] for i in SPLITS]), avg([U[n]["outside_clean"][i] for i in SPLITS]), avg([U[n]["outside_damaged"][i] for i in SPLITS])
            tst = f"{t['err']:.1f} / {t['mf1']:.4f}</td><td>{oc['acc']:.2%} / {od['acc']:.2%}"
        else:
            tst = "not scored (not a finalist)</td><td>-"
        better = sum(a < b for a, b in zip(r["errors"], base_e))
        cls = " class=a" if n == best else ""
        cand_rows.append(f"<tr><td{cls}><b>{LABEL.get(n, n)}</b><br>{cfgs[n].get('about', '')}</td><td>{' / '.join(map(str, r['errors']))}</td>"
                         f"<td><b>{r['mean']:.1f}</b></td><td>{r['macro_f1']:.4f}</td><td>{r['weighted_f1']:.4f}</td><td>{better if n != 'shipped' else '-'}</td><td>{tst}</td></tr>")
    cand = ("<table><tr><th>Full pipeline</th><th>Fold mistakes per split</th><th>Mean</th><th>Fold macro F1</th><th>Fold weighted F1</th>"
            "<th>Splits better than shipped</th><th>Tests: mistakes / macro F1</th><th>Outside clean / damaged accuracy</th></tr>" + "".join(cand_rows) + "</table>")

    # ---- counts
    n_screen = len(list(SCREEN.glob("*.json")))
    n_s1 = len(screen_rows("s1")); n_pair = len(screen_rows("pair"))
    n_feat = len({r["name"] for r in screen_rows("s1")})
    a_f, b_f, bt_f, wo_f = V["folds"]
    a_t, b_t, bt_t, wo_t = V["test"]
    a_c, b_c, *_ = V["outside_clean"]
    a_d, b_d, *_ = V["outside_damaged"]
    cw, cb = cost("shipped"), cost(best)

    summary = f"""<div class=win><b>In one look</b><ul>
<li><b>What was tried:</b> {n_screen} settings were scored on the same 5 splits x 5 folds: {n_s1} for the 5-class step ({n_feat} image/feature recipes, 11 classifier families, each tuned),
{n_pair} for the Speed 20 vs 30 specialist, then {len(ft)} complete pipelines built from the best pieces.</li>
<li><b>Best found ({best}):</b> {cfgs[best].get('about', '')}.</li>
<li><b>Folds:</b> {b_f['err']:.1f} mistakes per split vs {a_f['err']:.1f} for the shipped pipeline (fewer on {bt_f} of 5 splits); macro F1 {b_f['mf1']:.4f} vs {a_f['mf1']:.4f}.</li>
<li><b>Split tests</b> (scored once, after the choice): {b_t['err']:.1f} vs {a_t['err']:.1f} mistakes per test (fewer on {bt_t} of 5, more on {wo_t}); macro F1 {b_t['mf1']:.4f} vs {a_t['mf1']:.4f}.</li>
<li><b>Outside test</b> (2,250 photos each): clean {b_c['acc']:.2%} vs {a_c['acc']:.2%}; damaged {b_d['acc']:.2%} vs {a_d['acc']:.2%}.</li>
<li><b>Cost:</b> training one model {cb[0]:.0f} s vs {cw[0]:.0f} s; answering one photo {cb[2] + cb[1]:.1f} ms vs {cw[2] + cw[1]:.1f} ms; model file {cb[3]:.1f} MB vs {cw[3]:.1f} MB.</li>
<li><b>Where the gain comes from:</b> only the Speed 20 vs 30 step. The winner keeps today's 5-class step unchanged, so its Trucks, Priority and Straight
mistakes are identical to the shipped pipeline's; every gain is a Speed 20 or Speed 30 photo now read correctly. The specialist sees the left digit after
shifting it to a fixed position (the "anchored digit"), and a template matcher of that digit gives the combiner a third opinion.</li>
<li><b>The 5-class step was already near its best.</b> No other classifier family beat the tuned RBF SVM on the mistakes that matter (logistic regression and LDA + k-NN make
fewer mistakes in total, but those are Speed 20/30 swaps the specialist fixes anyway, and more of the others). The best image change (equalise, then CLAHE 8x8)
saves about 1 photo per split in screening, and in full pipelines it helped without the anchored digit but not with it: noise level.</li>
<li><b>Why F and not E:</b> E (ring-aligned stage 1) had the best fold mean (21.0 vs 22.0), but the rule fixed before testing prefers the simpler pipeline when
within 1 mistake per split. On the tests the two were level (6.0 vs 5.8 per test).</li>
</ul></div>"""
    how = f"""<div class=box><b>How it was tested</b><br>
<b>Splits:</b> 5 of the 23 comparison splits, picked at random with a fixed seed (Python random.Random(20261122).sample): {', '.join(SPLITS)}.
Each split = a test of whole signs + 5 folds over the other signs, exactly as in Comparison.pdf; every photo of a sign stays together and every training copy follows its source sign.<br>
<b>Screening</b> (cheap, to find good pieces): the 5-class step trained on original photos only and scored on the "mistakes that matter" = mistakes that are not a
Speed 20 &harr; 30 swap (the specialist re-decides those anyway); the Speed 20 vs 30 specialist trained on Speed 20/30 photos + their copies and scored on 20/30 photos.
Every variant got its own small grid of classifier settings (PCA size, C, gamma), not just the default.<br>
<b>Full pipelines:</b> the full train.py recipe (copies, 12%/18% crops, both stages, combiner fitted on inner out-of-fold scores). The rebuilt runner reproduces the shipped
pipeline <b>photo for photo</b> on all 5 splits (same answers as comparison/results/abdallah_runs.json).<br>
<b>Choice by folds only.</b> FINALISTS.md was written from fold scores before any test or outside score was computed; then the finalists and the shipped pipeline were scored once
on the 5 split tests and the outside test (2,250 clean + 2,250 damaged GTSRB photos of signs never trained on), with one model per split trained on all its non-test signs.</div>"""
    caveats = f"""<div class=box><b>Honest caveats</b><ul>
<li><b>The 5 split tests are not fully independent.</b> Every test sign of each chosen split also sits in the folds of the other 4 chosen splits
(checked: 223 of 223 signs; Codex pointed this out). The choice was made on all 25 folds together, so those test photos had already been seen as fold photos during the choice.
The split tests are therefore a re-check of the same photos in a different role, not fresh data. <b>Only the outside test is untouched by this search</b>
(an earlier session, Exploration.pdf, did score a related pipeline on it).</li>
<li><b>Many comparisons on the same folds.</b> {n_screen} screening settings and {len(ft)} full pipelines were all judged on the same 5 x 5 folds. Picking the best of that many
flatters the winner a little. Gains of about 1 photo per split (like the stage-1 contrast change) are inside that noise. The specialist gain is much larger and shows on
every split.</li>
<li><b>Only 5 splits</b>, all re-cuts of the same 232 signs; 7 Speed 20 signs in total. The split tests and the outside test are the independent check; the outside test is shared by all 5 models.</li>
<li><b>The anchored digit and the templates are not new.</b> They come from the earlier exploration round (Exploration.pdf), whose winner was similar; this search re-tuned them and
put them into one specialist SVM. So this is partly a confirmation of that finding on fresh tuning, not a new discovery.</li>
<li><b>Screens are guides.</b> Stage-1 screening used original photos only (no copies) and one shared scoring rule; a rejected setting rejects that configuration, not a whole method.
Tree models were tuned on far fewer settings (they are slow here: about 20 min per split for a forest).</li>
<li><b>Not tried:</b> deep CNNs (out of scope: no GPU framework installed, and not comparable with the classical pipeline); LightGBM / XGBoost (not installed); chi-squared kernels (memory).</li>
<li><b>Times</b> are on this laptop with 8 threads; "answer one photo" = feature extraction (8 threads, averaged over the outside photos) + model, not one-at-a-time latency.</li></ul></div>"""

    html = (f"<h1>Techniques: a wider, tuned search on 5 splits</h1>"
            f"<p>Goal: try many image-processing and classifier techniques, each properly tuned, and see whether any beats the pipeline that won Comparison.pdf "
            f"(the shipped one). Research code in Abdallah/Techniques; nothing in pipeline/, train.py or model.joblib was changed. Codex (gpt-6.1-sol, high reasoning) "
            f"proposed technique families and tuning grids and reviewed the code (it found 2 real bugs, both fixed before the full runs).</p>"
            f"{summary}{how}{METRIC_BOX}"
            f"<h2>Best found vs the shipped pipeline (W = shipped, B = best found; green row = best found)</h2>"
            + HEAD.replace("<table>", "<table class=hh>") + "".join(head_rows) + "</table>"
            f"<h2>Cost</h2><table><tr><th>Pipeline</th><th>5 fold models (one split)</th><th>Train one model (all non-test signs)</th><th>Features per photo</th>"
            f"<th>Model per photo</th><th>Answer one photo</th><th>Model file (xz)</th></tr>{cost_rows}</table>"
            f"{conf}<div class=pb></div>"
            f"<h2>All complete pipelines tried (fold scores; tests only for finalists)</h2>{cand}"
            f"<div class=box><pre style='white-space:pre-wrap;font-family:inherit'>{fin_txt}</pre></div>"
            f"<div class=pb></div><h2>Screen 1: classifiers on today's stage-1 features (mistakes per split, mean of 5)</h2>"
            f"<p>Each family tuned over its own grid. 'Mistakes that matter' = 5-class mistakes that are not a Speed 20 &harr; 30 swap.</p>{clf_table()}"
            f"<h2>Screen 2: image processing and features for the 5-class step</h2><p>Green = fewer mistakes that matter than today's stage 1 (tuned, {best_of([r for r in screen_rows('s1', {'base'}) if r['spec'][0] == 'svm'])['outside_mean']:.1f}).</p>{feat_table()}"
            f"<div class=pb></div><h2>Screen 3: the Speed 20 vs 30 specialist (20/30 mistakes per split, on true Speed 20/30 photos)</h2>{pair_table()}"
            f"{caveats}")
    tmp = HERE / "results" / "techniques_report.html"
    tmp.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS} tr.best td{{background:#e9f6ec}}</style></head><body>{html}</body></html>", encoding="utf-8")
    pdf = HERE / "Techniques.pdf"
    subprocess.run([EDGE, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", tmp.resolve().as_uri()],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("written", pdf)


if __name__ == "__main__":
    main()
