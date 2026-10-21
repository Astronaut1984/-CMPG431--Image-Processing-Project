"""
challenge.py — a fixed "challenge set" of realistic defects, written and committed BEFORE
any of the round-4 experiments were run, so that no choice can be tuned towards it.

Why: the stress test in evaluate.py reuses the training defect generator (augment.corrupt),
so a model trained on those defects is partly tested on its own training recipe. This set
uses different generators, and 4 of its 9 defect types appear in no training recipe at all.

Every image gets exactly one defect; the 9 types are spread evenly over the 6,960 images
(fixed seed 2026), and each held-out image is scored on its challenge copy.

    blob_occluder   irregular star-shaped blob (foliage, sticker, mud) across the sign centre
    branches        2-4 thick, bent lines crossing the sign (twigs, wires)
    specular_glare  saturated white ellipse with a soft halo, anywhere on the sign
    distance        far-away sign: shrunk to 12-20 px (nearest or linear), enlarged again
    jpeg            heavy JPEG compression (quality 8-20)                 not in any training recipe
    colour_haze     colour cast plus fog                                  not in any training recipe
    streaks         rain / snow streaks                                   not in any training recipe
    shift_scale     sign off-centre by 8-15% and rescaled 0.85-1.15       not in any training recipe
    compound        two of: distance, specular glare, motion blur, dark + noise

Round-4 adoption rules (also fixed before running; Docs/README.md section 7.14):
  A change is adopted only if, on the full two-stage pipeline with shuffles 0-2:
    1. its main target improves on EVERY shuffle:
       - ideas aimed at defects (realistic training defects): challenge weighted F1
       - ideas aimed at Speed 20 vs 30 (crop averaging, stage fusion): errors on clean images,
         by at least 3 images on average;
    2. nothing else gets materially worse: clean-image errors at most +3 on average,
       challenge and old-stress weighted F1 at most -0.002;
    3. it is then re-checked on new shuffles 3-5 and must not be worse there on its main target.
"""

import cv2
import numpy as np

SEED = 2026
TYPES = ("blob_occluder", "branches", "specular_glare", "distance", "jpeg", "colour_haze",
         "streaks", "shift_scale", "compound")


def _size(img):
    h, w = img.shape[:2]
    return h, w, min(h, w)


def blob_occluder(img, rng):
    h, w, s = _size(img)
    cx, cy = w / 2 + rng.uniform(-.15, .15) * w, h / 2 + rng.uniform(-.15, .15) * h
    n = int(rng.integers(8, 13))
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = rng.uniform(.18, .30) * s * rng.uniform(.5, 1.2, n)
    pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
    colour = [(40, 40, 40), (40, 90, 50), (30, 60, 90), (90, 90, 90)][int(rng.integers(4))]
    jitter = rng.integers(-15, 16, 3)
    out = img.copy()
    cv2.fillPoly(out, [pts], tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(colour, jitter)))
    return out


def branches(img, rng):
    h, w, s = _size(img)
    out = img.copy()
    for _ in range(int(rng.integers(2, 5))):
        side = int(rng.integers(4))
        p = np.array([[rng.uniform(0, w), 0], [rng.uniform(0, w), h], [0, rng.uniform(0, h)],
                      [w, rng.uniform(0, h)]][side], np.float64)
        target = np.array([w / 2, h / 2]) + rng.uniform(-.2, .2, 2) * s
        heading = np.arctan2(*(target - p)[::-1])
        pts = [p.copy()]
        for _ in range(int(rng.integers(5, 9))):
            heading += rng.uniform(-.5, .5)
            p = p + s * rng.uniform(.12, .22) * np.array([np.cos(heading), np.sin(heading)])
            pts.append(p.copy())
        thick = max(1, int(round(rng.uniform(.015, .04) * s)))
        colour = [(25, 45, 70), (30, 70, 40), (35, 35, 35)][int(rng.integers(3))]
        cv2.polylines(out, [np.array(pts, np.int32)], False, colour, thick, cv2.LINE_AA)
    return out


def specular_glare(img, rng):
    h, w, s = _size(img)
    centre = (int(w / 2 + rng.uniform(-.25, .25) * s), int(h / 2 + rng.uniform(-.25, .25) * s))
    axes = (max(1, int(rng.uniform(.10, .22) * s)), max(1, int(rng.uniform(.05, .15) * s)))
    core = np.zeros((h, w), np.float32)
    cv2.ellipse(core, centre, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
    halo = cv2.GaussianBlur(core, (0, 0), max(1.0, .6 * max(axes)))
    a = np.clip(core + 0.8 * halo, 0, 1)[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + 255.0 * a, 0, 255).astype(np.uint8)


def distance(img, rng):
    h, w, s = _size(img)
    t = int(rng.integers(12, 21))
    out = img
    if s > t:
        f = t / s
        small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))),
                           interpolation=[cv2.INTER_NEAREST, cv2.INTER_LINEAR][int(rng.integers(2))])
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(out, (0, 0), 0.5)


def jpeg(img, rng):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(8, 21))])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def colour_haze(img, rng):
    f = img.astype(np.float32) * rng.uniform(.75, 1.25, 3)
    fog = rng.uniform(.25, .5)
    f = f * (1 - fog) + rng.uniform(170, 220) * fog
    return np.clip(f, 0, 255).astype(np.uint8)


def streaks(img, rng):
    h, w, s = _size(img)
    layer = np.zeros((h, w), np.float32)
    slant = np.deg2rad(rng.uniform(60, 80) * rng.choice([-1, 1]))
    for _ in range(int(rng.integers(20, 61))):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        L = rng.uniform(.1, .3) * s
        a = slant + rng.uniform(-.09, .09)
        cv2.line(layer, (int(x), int(y)), (int(x + L * np.cos(a)), int(y + L * np.sin(a))),
                 float(rng.uniform(.6, .9)), 1, cv2.LINE_AA)
    a = layer[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + rng.uniform(200, 255) * a, 0, 255).astype(np.uint8)


def shift_scale(img, rng):
    h, w, _ = _size(img)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, rng.uniform(.85, 1.15))
    M[0, 2] += rng.choice([-1, 1]) * rng.uniform(.08, .15) * w
    M[1, 2] += rng.choice([-1, 1]) * rng.uniform(.08, .15) * h
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _motion_blur(img, rng):
    s = _size(img)[2]
    k = max(3, int(rng.uniform(.08, .14) * s) | 1)
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0
    ker = cv2.warpAffine(ker, cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1), (k, k))
    return cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))


def _dark_noise(img, rng):
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** rng.uniform(1.8, 2.6), 0, 255).astype(np.uint8)
    out = cv2.LUT(img, lut).astype(np.float32) + rng.normal(0, 8, img.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def compound(img, rng):
    parts = [distance, specular_glare, _motion_blur, _dark_noise]
    i, j = rng.choice(len(parts), 2, replace=False)
    return parts[j](parts[i](img, rng), rng)


DEFECTS = {"blob_occluder": blob_occluder, "branches": branches, "specular_glare": specular_glare,
           "distance": distance, "jpeg": jpeg, "colour_haze": colour_haze, "streaks": streaks,
           "shift_scale": shift_scale, "compound": compound}


def build_challenge(images, seed=SEED):
    """One challenge copy per image; defect types spread evenly and shuffled. Returns (images, types)."""
    rng = np.random.default_rng(seed)
    kinds = np.array([TYPES[i % len(TYPES)] for i in range(len(images))])
    rng.shuffle(kinds)
    return [DEFECTS[k](im, rng) for im, k in zip(images, kinds)], kinds
