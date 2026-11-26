"""final_check_partial.py - summarise Techniques/results/final_check/*.json for the splits finished by BOTH pipelines.

    py -3.13 -m Techniques.final_check_partial        (from Abdallah/)
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np  # noqa: E402

from comparison import common as C  # noqa: E402
from exploration import common as E  # noqa: E402
from Techniques.final_check import OUT, metrics  # noqa: E402

_, y, _, _ = E.photos()
R = {p: json.loads((OUT / f"{p}.json").read_text()) for p in ("submitted", "F")}
keys = ["1", "2", "3", "4", "5", "test"]
done = [s for s in dict.fromkeys(k.split("/")[0] for k in R["submitted"]) if s != "ALL"
        and all(f"{s}/{k}" in R[p] for p in R for k in keys)]
print("complete splits:", done)
for p, r in R.items():
    cv = []; te = []
    for s in done:
        idx = sum((r[f"{s}/{k}"]["idx"] for k in keys[:5]), []); pr = sum((r[f"{s}/{k}"]["pred"] for k in keys[:5]), [])
        cv.append(metrics(y[idx], np.array(pr)))
        te.append(metrics(y[r[f"{s}/test"]["idx"]], np.array(r[f"{s}/test"]["pred"])))
    line = f"{p:9s} CV wrong {[c['wrong'] for c in cv]} mean {np.mean([c['wrong'] for c in cv]):.1f} acc {np.mean([c['acc'] for c in cv]):.4f} " \
           f"wF1 {np.mean([c['wf1'] for c in cv]):.4f} mF1 {np.mean([c['mf1'] for c in cv]):.4f} | test wrong {[c['wrong'] for c in te]} " \
           f"mean {np.mean([c['wrong'] for c in te]):.2f} acc {np.mean([c['acc'] for c in te]):.4f} wF1 {np.mean([c['wf1'] for c in te]):.4f} mF1 {np.mean([c['mf1'] for c in te]):.4f}"
    print(line)
    if "ALL/all" in r:
        a = r["ALL/all"]
        for kind in ("clean", "damaged"):
            m = metrics(np.asarray(C.outside_files(kind)[1]), np.array(a["pred"][kind]))
            print(f"   outside {kind}: wrong {m['wrong']} acc {m['acc']:.4f} wF1 {m['wf1']:.4f} mF1 {m['mf1']:.4f}")
        print(f"   all-data fit {a['fit_s']:.0f}s (3 jobs at once), predict {a['predict_ms_per_photo']:.2f} ms/photo")
