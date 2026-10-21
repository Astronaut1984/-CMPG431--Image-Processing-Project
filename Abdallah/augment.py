"""
augment.py — synthetic image variations, used ONLY at training time.

Three uses:
  * jitter(): small, realistic changes (pose, light, blur) to multiply the rare
    Speed 20 class, which has only 7 physical signs in the training set.
  * corrupt(): the defects named in the brief (uneven lighting, glare, partial
    occlusion, blur, noise), used both as extra training data and as a stress
    test of the trained model.
  * transplant(): Poisson-blend the left digit of one speed sign into another
    (a "2" into Speed 30 signs, or a "3" into Speed 20 signs).
All random functions take a numpy Generator so results are reproducible.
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


# ----------------------------------------------------------------------------- digit transplant
def transplant(host, donor, crop=0.15, S=64, mode="match"):
    """Copy the LEFT digit of `donor` into `host`.

    Speed 20 has only 7 physical signs. Pasting their "2" into Speed 30 signs gives the
    "2" on many other signs, lightings and backgrounds, so the classifier cannot lean on
    the look of those 7 signs. Both images are cropped like the pipeline (15% border),
    brought to S x S, the box rows 20-80% / columns 10-50% (the left digit) is pasted,
    and the result is written back into the host at its own size. Training data only.
      mode="match":   per channel, the donor box gets the host box's mean and contrast
                      (so the new digit is as dark / bright as the old one), feathered edges
      mode="poisson": Poisson (seamless) cloning; keeps the donor's own contrast
    """
    def box(img):                                     # same rounding as features.crop_border
        h, w = img.shape[:2]
        dy, dx = int(round(crop * h)), int(round(crop * w))
        return dy, h - dy, dx, w - dx

    hy0, hy1, hx0, hx1 = box(host)
    dy0, dy1, dx0, dx1 = box(donor)
    a = cv2.resize(host[hy0:hy1, hx0:hx1], (S, S), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(donor[dy0:dy1, dx0:dx1], (S, S), interpolation=cv2.INTER_CUBIC)
    y0, y1, x0, x1 = int(.2 * S), int(.8 * S), int(.1 * S), int(.5 * S)
    mask = np.zeros((S, S), np.uint8)
    mask[y0:y1, x0:x1] = 255
    if mode == "poisson":
        out = cv2.seamlessClone(b, a, mask, ((x0 + x1) // 2, (y0 + y1) // 2), cv2.NORMAL_CLONE)
    else:
        pa = a[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        pb = b[y0:y1, x0:x1].reshape(-1, 3).astype(np.float32)
        scale = pa.std(0) / (pb.std(0) + 1e-3)
        bb = (b.astype(np.float32) - pb.mean(0)) * scale + pa.mean(0)
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 1.5)[..., None]
        out = np.clip(a * (1 - alpha) + bb * alpha, 0, 255).astype(np.uint8)
    res = host.copy()
    res[hy0:hy1, hx0:hx1] = cv2.resize(out, (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_AREA)
    return res
