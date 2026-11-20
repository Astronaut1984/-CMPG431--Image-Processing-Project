"""
locate.py - find a red-ringed sign that is NOT centred, and re-centre the photo on it.

Today's pipeline cuts a fixed 15% border and reads the digits at fixed places. When the sign is
shrunk and pushed toward a corner, those places miss the digits (idea 1: corner-placed Speed 20
read correctly 0-2% of the time). This module finds the red ring and, only when it is confidently
off-centre, crops the photo around it, so the unchanged pipeline sees a centred sign again.

How (Codex/astra idea 2, "red-ring template matching"):
1. The "how red" map of the whole photo, shrunk so its short side is 64 px.
2. For radii 9-30 px, a ring-shaped template (red rim 0.75-1.05 x radius) minus a disc template
   (inside 0.6 x radius) is slid over the map; the best (centre, radius) wins.
3. Ring coverage: share of 16 points around the found circle that are red.
4. GATE - re-centre only if ALL hold, otherwise the photo is left exactly as it is:
     - the found centre is off the photo centre by more than 14% of the short side;
     - the sign is clearly smaller than a normally framed one (radius < 0.30 x short side; normal signs ~0.34);
     - the ring beats the best centred ring by a margin (score + 0.25);
     - at least 75% of the ring is red;
     - almost no red just outside the ring (mean redness < 0.12 at 1.25-1.6 x radius): otherwise
       the "ring" is a detail inside a bigger red sign (Priority triangle, truck symbol).
   Measured 2026-11-19: with these settings the gate fires on 0 of the 6,960 normal photos and on
   about half of synthetic corner-placed speed signs.
5. Re-centre: a square of half-size 1.25 x radius around the found centre (a normally framed
   GTSRB sign has radius ~0.4 of the photo), edges padded by repetition.

Only red-ringed signs (Speed 20/30, No trucks, Priority's triangle rim partly) can trigger it;
blue "Straight" signs have no red ring.
"""

import cv2
import numpy as np

from pipeline.images import redness, to_bgr

SIDE = 64
RADII = range(9, 31)
GATE_OFFSET, GATE_RADIUS, GATE_MARGIN, GATE_COVERAGE, GATE_OUT_RED = 0.14, 0.30, 0.25, 0.75, 0.12
HALF_SIZE = 1.25


def _kernels(r):
    k = int(np.ceil(1.1 * r))
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    d = np.hypot(yy, xx)
    ring = ((d >= 0.75 * r) & (d <= 1.05 * r)).astype(np.float32)
    disc = (d <= 0.6 * r).astype(np.float32)
    return ring / ring.sum(), disc / disc.sum()


KERNELS = {r: _kernels(r) for r in RADII}
ANGLES = np.linspace(0, 2 * np.pi, 16, endpoint=False)


def locate(img):
    """Best red ring in the photo. Returns a dict in ORIGINAL pixel units, plus the gate decision."""
    img = to_bgr(img)
    h, w = img.shape[:2]
    k = SIDE / min(h, w)
    small = cv2.resize(img, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    R = redness(small).astype(np.float32) / 255.0
    H, W = R.shape
    best, centred = (-1.0, 0, 0, 0), -1.0
    cy0, cx0 = (H - 1) / 2, (W - 1) / 2
    for r, (ring, disc) in KERNELS.items():
        if 2 * r > min(H, W) * 1.1:
            continue
        s = cv2.filter2D(R, -1, ring, borderType=cv2.BORDER_CONSTANT) - \
            cv2.filter2D(R, -1, disc, borderType=cv2.BORDER_CONSTANT)
        y, x = np.unravel_index(int(np.argmax(s)), s.shape)
        if s[y, x] > best[0]:
            best = (float(s[y, x]), int(y), int(x), r)
        centred = max(centred, float(s[int(round(cy0)), int(round(cx0))]))
    score, y, x, r = best
    py = np.clip((y + 0.9 * r * np.sin(ANGLES)).round().astype(int), 0, H - 1)
    px = np.clip((x + 0.9 * r * np.cos(ANGLES)).round().astype(int), 0, W - 1)
    coverage = float(np.mean(R[py, px] > 0.25))
    offset = float(np.hypot(y - cy0, x - cx0) / min(H, W))
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot(yy - y, xx - x) / r
    band = (d > 1.25) & (d < 1.6)
    out_red = float(R[band].mean()) if band.any() else 0.0      # red just outside: a bigger sign around it
    fire = (offset > GATE_OFFSET and r / min(H, W) < GATE_RADIUS and score > centred + GATE_MARGIN
            and coverage >= GATE_COVERAGE and out_red < GATE_OUT_RED)
    return {"cx": x / k, "cy": y / k, "r": r / k, "score": score, "centred_score": centred, "out_red": out_red,
            "coverage": coverage, "offset": offset, "radius_share": r / min(H, W), "fire": bool(fire)}


def recentre(img, cx, cy, r):
    """Square crop of half-size HALF_SIZE x r around (cx, cy), padded by edge repetition."""
    img = to_bgr(img)
    half = max(2, int(round(HALF_SIZE * r)))
    pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_REPLICATE)
    x, y = int(round(cx)) + half, int(round(cy)) + half
    return pad[y - half:y + half, x - half:x + half]


def maybe_recentre(img):
    """The photo to classify: re-centred if the gate fires, else the photo unchanged."""
    loc = locate(img)
    return (recentre(img, loc["cx"], loc["cy"], loc["r"]) if loc["fire"] else img), loc


def oracle_recentre(img_placed, scale, shift_x, shift_y):
    """Where the original photo really sits inside a synthetic corner copy (research.offcentre.place)."""
    h, w = img_placed.shape[:2]
    cx, cy = w / 2 + shift_x * w, h / 2 + shift_y * h
    x0, x1 = int(round(cx - scale * w / 2)), int(round(cx + scale * w / 2))
    y0, y1 = int(round(cy - scale * h / 2)), int(round(cy + scale * h / 2))
    return img_placed[max(0, y0):y1, max(0, x0):x1]
