"""
common.py - what both comparison runners share: the splits, the photo lists and the result-file layout.

Result file (comparison/results/<pipeline>_runs.json), the same for every pipeline:
    photos        the 6,960 training photo names (load order), labels, track of each
    outside       {"clean"|"damaged": {"names", "labels"}}  (2,250 GTSRB test photos each)
    splits        {split id: {"fold_pred": [label or -1 per photo], "fold_of_photo": [1-5 or 0], "seconds"}}
                  fold_pred = each pool photo predicted by the model of the fold that held it out;
                  -1 = the photo is in this split's test.
    tests         {test id: {"test_pred": [label or -1 per photo], "outside_clean": [...],
                   "outside_damaged": [...], "seconds"}}
                  one model per test id, trained on ALL of that split's non-test signs
                  (shuffles sharing a test id share this model).
"""
import json
import pathlib

import numpy as np

ABD = pathlib.Path(__file__).resolve().parent.parent
REPO = ABD.parent
SPLITS = ABD / "comparison" / "splits" / "all_splits.json"
RESULTS = ABD / "comparison" / "results"
TRAIN_DIR = ABD / "images" / "training_set"
OUTSIDE = ABD / "images" / "outside_tests"


def load_splits():
    """All 43 splits in all_splits.json (kept for the record)."""
    return json.loads(SPLITS.read_text(encoding="utf-8"))["splits"]


def active_splits():
    """The 23 splits actually run. 2026-11-20 the user cut the run time: the 10 new tests keep only
    their first fold shuffle (s0); Ali's 10 splits and the locked test's 3 shuffles all stay.
    Every one of the 11 own tests is still scored, so the test sets still vary."""
    return [s for s in load_splits() if not (s["family"] == "new" and s["shuffle"] > 0)]


def outside_files(kind):
    """Sorted (path, label, 'class/name') of an outside folder."""
    files = sorted((OUTSIDE / kind).rglob("*.png"))
    return files, np.array([int(p.parent.name) for p in files]), [f"{p.parent.name}/{p.name}" for p in files]


def track_of(name):
    """'00010_00033_00006.png' with label 2 -> '2_00033' (the id used in all_splits.json)."""
    return name.split("_")[1]


def load_results(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def save_results(path, rep):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rep, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def order(splits):
    """Run order: one test id after another, so a partial run already covers whole tests."""
    seen, out = [], {}
    for s in splits:
        if s["test_id"] not in out:
            seen.append(s["test_id"])
            out[s["test_id"]] = []
        out[s["test_id"]].append(s)
    return [(t, out[t]) for t in seen]
