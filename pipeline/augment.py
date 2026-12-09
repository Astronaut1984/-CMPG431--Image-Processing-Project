"""
augment.py — synthetic image variations, used ONLY at training time.

Two uses:
  * jitter(): small, realistic changes (pose, light, blur) to multiply the rare
    Speed 20 class, which has only 7 physical signs in the training set.
  * corrupt(): the defects named in the brief (uneven lighting, glare, partial
    occlusion, blur, noise, darkness), used both as extra training data and as a
    stress test of the trained model.
All functions take a numpy Generator so results are reproducible.
"""

import cv2
import numpy as np


def jitter(img, rng):
    """Small rotation / scale / shift + gamma + optional light blur."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-8, 8), rng.uniform(0.92, 1.08))
    M[0, 2] += rng.uniform(-1, 1) * 0.04 * w            # explicit shift, up to 4%
    M[1, 2] += rng.uniform(-1, 1) * 0.04 * h
    out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
    out = gamma(out, rng.uniform(0.6, 1.6))
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.5, 1.2))
    return out


# ----------------------------------------------------------------------------- defects
def gamma(img, g):
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def uneven_light(img, rng):
    """Multiply by a linear brightness ramp in a random direction (0.35x .. 1.3x)."""
    h, w = img.shape[:2]
    a = rng.uniform(0, 2 * np.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (np.cos(a) * (xx / w - .5) + np.sin(a) * (yy / h - .5)) + .5     # 0..1 across the image
    lo, hi = rng.uniform(0.35, 0.7), rng.uniform(1.0, 1.3)
    gain = lo + (hi - lo) * np.clip(t, 0, 1)
    return np.clip(img.astype(np.float32) * gain[..., None], 0, 255).astype(np.uint8)


def glare(img, rng):
    """Add a bright, soft white blob (specular reflection)."""
    h, w = img.shape[:2]
    cx, cy = rng.uniform(.2, .8) * w, rng.uniform(.2, .8) * h
    r = rng.uniform(.12, .3) * min(h, w)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r)) * rng.uniform(0.6, 1.0)
    out = img.astype(np.float32) * (1 - blob[..., None]) + 255.0 * blob[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def occlude(img, rng):
    """Cover 10-25% of the sign (the central 70% box) with a flat rectangle
    entering from one side, like a branch, pole or another sign."""
    h, w = img.shape[:2]
    out = img.copy()
    x0, y0, sw, sh = int(.15 * w), int(.15 * h), int(.7 * w), int(.7 * h)   # sign box
    frac = rng.uniform(0.10, 0.25)
    colour = rng.integers(0, 256, 3).tolist()
    side = rng.integers(4)                          # 0 top, 1 bottom, 2 left, 3 right
    if side < 2:
        bh = max(1, int(round(frac * sh)))
        ys = y0 if side == 0 else y0 + sh - bh
        out[ys:ys + bh, x0:x0 + sw] = colour
    else:
        bw = max(1, int(round(frac * sw)))
        xs = x0 if side == 2 else x0 + sw - bw
        out[y0:y0 + sh, xs:xs + bw] = colour
    return out


def blur(img, rng):
    if rng.random() < 0.5:                   # out of focus
        s = rng.uniform(0.8, 1.6) * max(img.shape[:2]) / 40
        return cv2.GaussianBlur(img, (0, 0), s)
    k = max(3, int(rng.uniform(.08, .16) * max(img.shape[:2])) | 1)   # motion blur
    ker = np.zeros((k, k), np.float32)
    ker[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2 - .5, k / 2 - .5), rng.uniform(0, 180), 1)
    ker = cv2.warpAffine(ker, M, (k, k))
    return cv2.filter2D(img, -1, ker / max(ker.sum(), 1e-6))


def noise(img, rng):
    n = rng.normal(0, rng.uniform(6, 16), img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def dark(img, rng):
    return gamma(img, rng.uniform(1.6, 2.6))


DEFECTS = {"uneven_light": uneven_light, "glare": glare, "occlusion": occlude,
           "blur": blur, "noise": noise, "dark": dark}


def corrupt(img, rng, name=None):
    """Apply one named defect, or a random one if `name` is None."""
    if name is None:
        name = list(DEFECTS)[rng.integers(len(DEFECTS))]
    return DEFECTS[name](img, rng)


# ----------------------------------------------------------------------------- realistic defects
# Added in round 4 (an earlier tuning round): the dataset's own occluders are polygons across
# the sign, glare is often clipped, and far-away signs are tiny. These copy that.

def polygon_occluder(img, rng):
    """Dark convex polygon over the sign centre."""
    h, w = img.shape[:2]
    s = min(h, w)
    cx, cy = w / 2 + rng.uniform(-.12, .12) * w, h / 2 + rng.uniform(-.12, .12) * h
    half = rng.uniform(.15, .25) * s
    pts = np.stack([cx + rng.uniform(-half, half, 6), cy + rng.uniform(-half, half, 6)], 1).astype(np.int32)
    out = img.copy()
    cv2.fillConvexPoly(out, cv2.convexHull(pts), tuple(int(v) for v in rng.integers(0, 70, 3)))
    return out


def thin_bars(img, rng):
    """1-2 straight dark bars across the sign (poles, wires)."""
    h, w = img.shape[:2]
    s = min(h, w)
    out = img.copy()
    for _ in range(int(rng.integers(1, 3))):
        a = rng.uniform(0, np.pi)
        cx, cy = w / 2 + rng.uniform(-.2, .2) * s, h / 2 + rng.uniform(-.2, .2) * s
        d = np.array([np.cos(a), np.sin(a)]) * s
        cv2.line(out, (int(cx - d[0]), int(cy - d[1])), (int(cx + d[0]), int(cy + d[1])),
                 tuple(int(v) for v in rng.integers(0, 60, 3)), max(1, int(round(rng.uniform(.02, .05) * s))))
    return out


def hard_glare(img, rng):
    """Clipped, nearly opaque bright disc (glare() above is a soft blend)."""
    h, w = img.shape[:2]
    s = min(h, w)
    mask = np.zeros((h, w), np.float32)
    centre = (int(w / 2 + rng.uniform(-.25, .25) * s), int(h / 2 + rng.uniform(-.25, .25) * s))
    cv2.circle(mask, centre, max(1, int(rng.uniform(.08, .18) * s)), 1.0, -1)
    a = cv2.GaussianBlur(mask, (0, 0), 1.0)[..., None]
    return np.clip(img.astype(np.float32) * (1 - a) + rng.uniform(235, 255) * a, 0, 255).astype(np.uint8)


def low_res(img, rng):
    """Shrink to a 14-24 px sign and enlarge again: a far-away sign."""
    h, w = img.shape[:2]
    t = int(rng.integers(14, 25))
    if min(h, w) <= t:
        return img
    f = t / min(h, w)
    small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def training_defect(img, rng):
    """The defect given to each training copy: half the time one of the 6 defects above,
    otherwise a polygon occluder, thin bars, hard glare, low resolution, or low resolution
    followed by glare / noise / uneven light."""
    if rng.random() < 0.5:
        return corrupt(img, rng)
    k = int(rng.integers(5))
    if k == 4:
        return DEFECTS[("glare", "noise", "uneven_light")[int(rng.integers(3))]](low_res(img, rng), rng)
    return (polygon_occluder, thin_bars, hard_glare, low_res)[k](img, rng)


def rain_streaks(img, rng):
    """Parallel rain streaks drawn like the TA's rain (Ali / George): darken to 85%, 9-22 thin
    streaks, a 3 x 3 box blur of the streak mask added as brightness, capped at 217."""
    h, w = img.shape[:2]
    s = min(h, w)
    out = img.astype(np.float32) * 0.85
    rain_layer = np.zeros((h, w), np.uint8)
    angle = np.deg2rad(rng.uniform(60.0, 120.0))
    length = rng.uniform(0.15, 0.28) * s
    vector = np.array([np.cos(angle), np.sin(angle)]) * max(1.0, length - 1.0) / 2.0
    n_streaks = int(rng.integers(9, 23))
    for _ in range(n_streaks):
        centre = np.array([rng.uniform(0, w), rng.uniform(0, h)])
        p1 = np.rint(centre - vector).astype(int)
        p2 = np.rint(centre + vector).astype(int)
        cv2.line(rain_layer, tuple(p1), tuple(p2), 1, 1, cv2.LINE_4)
    counts = cv2.boxFilter(rain_layer.astype(np.float32), -1, (3, 3), normalize=False, borderType=cv2.BORDER_REFLECT_101)
    out = np.clip(out + 21.675 * counts[..., None], 0.0, 217.0)
    return np.rint(out).astype(np.uint8)


def homemade_defect(img, rng):
    """The homemade defect of the M2 training copies (signs other than Speed 20): one of 9 at random,
    equally likely: uneven light, glare blob, blur, noise, dark, hard glare, low resolution,
    low resolution + glare / noise / uneven light, rain streaks.
    Not used any more (unlike the TA's damage): bar occluder, solid polygon, thin bars."""
    k = int(rng.integers(9))
    if k < 5:
        return DEFECTS[("uneven_light", "glare", "blur", "noise", "dark")[k]](img, rng)
    if k == 5:
        return hard_glare(img, rng)
    if k == 6:
        return low_res(img, rng)
    if k == 7:
        return DEFECTS[("glare", "noise", "uneven_light")[int(rng.integers(3))]](low_res(img, rng), rng)
    return rain_streaks(img, rng)
