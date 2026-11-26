"""
compare_pipes.py - paired comparison of two stack.py pipeline results (25 folds): per split, photo-level fixes / new
mistakes, mistakes by true class, and by physical sign (Codex: report paired differences and sign sensitivity).

    py -3.13 -m Techniques.compare_pipes "<name A>" "<name B>"      (from Abdallah/)
"""
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from exploration import common as E  # noqa: E402
from Techniques import free  # noqa: E402
import numpy as np  # noqa: E402

CLS = ["S20", "S30", "Trucks", "Prio", "Straight"]


def load(name):
    for f in free.jglob(HERE / "results" / "stack"):
        s = free.jload(f)
        if s["spec"].get("name") == name and s["spec"].get("folds") == "all":
            return s
    raise KeyError(name)


def wrong(r, y):
    return {(k, p): int(pr) for k, v in r["splits"].items() for p, pr in zip(v["photos"], v["pred"]) if pr != y[p]}


def main():
    _, y, g, _ = E.photos()
    A, B = load(sys.argv[1]), load(sys.argv[2])
    wa, wb = wrong(A, y), wrong(B, y)
    print(f"A = {sys.argv[1]}: {A['errors']} mistakes ({A['outside_pair']} outside the pair)")
    print(f"B = {sys.argv[2]}: {B['errors']} mistakes ({B['outside_pair']} outside the pair)")
    print("per split A / B:", ", ".join(f"{s} {A['mistakes_per_split'][s]}/{B['mistakes_per_split'][s]}" for s in sorted(A["mistakes_per_split"])))
    fixed, new = set(wa) - set(wb), set(wb) - set(wa)
    print(f"B fixes {len(fixed)} of A's mistakes and adds {len(new)}")
    for nm, S in (("fixed", fixed), ("new", new)):
        print(f"  {nm} by true class:", dict(collections.Counter(CLS[y[p]] for _, p in S)))
        c = collections.Counter(g[p] for _, p in S)
        print(f"  {nm} by sign (top 6 of {len(c)} signs):", c.most_common(6))


if __name__ == "__main__":
    main()
