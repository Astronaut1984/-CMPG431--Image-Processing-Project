"""
preview_rain.py — Side-by-side visual comparison of:
    Original (clean)  |  Our augment.rain_streaks()  |  Real outside_tests/by_kind/rain_high

Run from your imageprocessing environment:
    python preview_rain.py
Saves: ../eval_report/rain_preview.png
"""
import pathlib
import cv2
import numpy as np

from pipeline.augment import rain_streaks
from pipeline.images import decode_image

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
CLEAN_DIR = ROOT / "images" / "outside_tests" / "clean"
RAIN_DIR = ROOT / "images" / "outside_tests" / "by_kind" / "rain_high"
OUT_PATH = ROOT / "eval_report" / "rain_preview.png"


def main():
    rng = np.random.default_rng(42)
    samples = []
    for c in range(5):
        files = sorted((CLEAN_DIR / str(c)).glob("*.png"))
        for f in files[:2]:  # 2 per class = 10 examples
            samples.append((c, f))

    tile = 140
    gap = 10
    pad = 16
    hdr_h = 40
    cols = 3  # Original | Ours | Real rain_high
    rows = len(samples)

    canvas_w = pad * 2 + cols * tile + (cols - 1) * gap
    canvas_h = hdr_h + pad * 2 + rows * tile + (rows - 1) * gap
    canvas = np.full((canvas_h, canvas_w, 3), (242, 242, 242), dtype=np.uint8)
    canvas[:hdr_h, :] = (40, 42, 46)

    font = cv2.FONT_HERSHEY_SIMPLEX
    headers = ["Original (clean)", "Our rain_streaks()", "Real rain_high"]
    for i, htxt in enumerate(headers):
        cv2.putText(canvas, htxt, (pad + i * (tile + gap) + 4, 26), font, 0.45, (240, 240, 240), 1, cv2.LINE_AA)

    for r, (cls, fpath) in enumerate(samples):
        orig = decode_image(fpath.read_bytes())
        ours = rain_streaks(orig, rng)
        real_path = RAIN_DIR / str(cls) / fpath.name
        real = decode_image(real_path.read_bytes()) if real_path.exists() else orig

        y0 = hdr_h + pad + r * (tile + gap)
        for c_idx, im in enumerate((orig, ours, real)):
            x0 = pad + c_idx * (tile + gap)
            canvas[y0 : y0 + tile, x0 : x0 + tile] = cv2.resize(im, (tile, tile), interpolation=cv2.INTER_CUBIC)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_PATH), canvas)
    print(f"Saved comparison sheet -> {OUT_PATH}")


if __name__ == "__main__":
    main()
