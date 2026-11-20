"""crop_newfolds.py - the baseline of baseline_newfolds.py with a different border crop.
    py -3.13 -m research.crop_newfolds --data ../Training_Set --crop 0.10
Multi-crop copies become (crop-0.03, crop+0.03), clipped at 0. Locked test not used."""
import functools, pathlib, sys
import train as T
from pipeline import features as F
from research import baseline_newfolds as B

def main():
    c = float(sys.argv[sys.argv.index("--crop") + 1])
    T.stage1_features = functools.partial(F.stage1_features, crop=c)
    T.digit_features = functools.partial(F.digit_features, crop=c)
    T.MULTI_CROPS = (max(c - 0.03, 0.0), c + 0.03)
    out = B.HERE / "results" / f"newfolds_crop{int(round(c * 100)):02d}.json"
    sys.argv = [sys.argv[0], "--data", sys.argv[sys.argv.index("--data") + 1], "--out", str(out)]
    B.main()

if __name__ == "__main__":
    main()
