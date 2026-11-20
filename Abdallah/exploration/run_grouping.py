"""run_grouping.py - test-time grouping (frozen settings) on all 43 splits for one pipeline.
    py -3.13 -m exploration.run_grouping ring_mc digit+anchor+templates"""
import json
import sys

from exploration import common as C, grouping as G

s1, ops = sys.argv[1], [o for o in sys.argv[2].split("+") if o]
ids = [s["id"] for s in C.all_splits()]
r = G.evaluate_local(s1, ops, ids, keep_frames=(30, 10, 5, 3), k=5, unsure=0.8, agree=0.7)
for k, v in r.items():
    print(k, v, f"mean per split before {v['before'] / 43:.2f} after {v['after'] / 43:.2f}")
(C.RESULTS / f"grouping_{s1}__{'-'.join(ops)}.json").write_text(json.dumps({str(k): v for k, v in r.items()}, indent=1))
