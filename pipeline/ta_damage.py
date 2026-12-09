"""
ta_damage.py — TA-style damage for training copies (training only; predict.py never uses it).

The TA damaged the training photos with three kinds of damage: dark polygons, glare discs and
rain streaks, each with a small brightness/contrast change. We measured the exact drawing of each
one by comparing every given photo with its GTSRB original (6,760 usable measurements, stored in
ta_damage_pool.json.gz). This module redraws those measured damages on top of a photo.

ta_more(photo, rng) adds MORE TA damage on top of a given photo (which already carries 0 or 1):
  50%: one or two damages at the TA's own strength (so 2-3 end up stacked)
  50%: one damage at high (top quarter) or extreme (top tenth, a bit bigger) strength
Measured on Phase 0, the hidden test looks like this heavier damage, not like the training photos.
"""

import copy
import gzip
import json
import pathlib

import cv2
import numpy as np

POOL = pathlib.Path(__file__).with_name("ta_damage_pool.json.gz")
FAMILIES = ("polygon", "disc", "rain")


def paint_objects(base, objects):
    """Draw measured damage objects (polygons, glare discs, rain streaks) on a float image."""
    out = base.astype(float).copy()
    h, w = out.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    rain_layer = np.zeros((h, w), np.uint8)
    rain_step = 0.
    rain_clip = 255.
    for obj in objects:
        kind = obj["kind"]
        mask = np.zeros((h, w), np.uint8)
        if kind == "polygon":
            contours = [np.rint(np.asarray(c) * [w, h]).astype(np.int32)
                        for c in obj.get("contours", [obj.get("outline", obj.get("vertices"))])]
            cv2.drawContours(mask, contours, -1, 1, cv2.FILLED)
        elif kind in ("disc", "ring"):
            if "layers" in obj:
                before = out.copy()
                for layer in obj["layers"]:
                    region = np.ones((h, w), np.uint8) if layer.get("full_frame") else np.zeros((h, w), np.uint8)
                    if not layer.get("full_frame"):
                        centre = np.rint(np.asarray(layer["centre"]) * [w, h]).astype(int)
                        cv2.circle(region, tuple(centre), max(0, round(layer["radius"] * min(w, h))), 1, -1, cv2.LINE_8)
                    region = region.astype(bool)
                    aa = layer["alpha"]
                    out[region] = before[region] * (1 - aa) + np.asarray(layer["colour"]) * aa
                continue
            cx, cy = np.asarray(obj["centre"]) * [w, h]
            radius = obj["radius"] * min(w, h)
            distance = np.hypot(xx - cx, yy - cy)
            mask = ((distance <= radius) & (distance >= obj.get("inner_radius", 0) * min(w, h))).astype(np.uint8)
        elif kind == "rain":
            p1, p2 = np.rint(np.asarray(obj["ends"]) * [w, h]).astype(int)
            if obj.get("mode") == "additive_box3":
                if "contours" in obj:
                    outlines = [np.rint(np.asarray(c) * [w, h]).astype(np.int32) for c in obj["contours"]]
                    component = np.zeros((h, w), np.uint8)
                    cv2.drawContours(component, outlines, -1, 1, cv2.FILLED)
                    rain_layer |= component
                else:
                    cv2.line(rain_layer, tuple(p1), tuple(p2), 1, max(1, round(obj["width"] * min(w, h))), cv2.LINE_4)
                rain_step = obj["additive_step"]
                rain_clip = obj["clip_max"]
                continue
            cv2.line(mask, tuple(p1), tuple(p2), 1, max(1, round(obj["width"] * min(w, h))), cv2.LINE_8)
        else:
            raise ValueError(kind)
        alpha = obj["alpha"] * mask[..., None]
        out = out * (1 - alpha) + np.asarray(obj["colour"]) * alpha
    if rain_step:
        counts = cv2.boxFilter(rain_layer.astype(float), -1, (3, 3), normalize=False, borderType=cv2.BORDER_REFLECT_101)
        out = np.clip(out + rain_step * counts[..., None], 0, rain_clip)
    return out


def _global_change(image, a, b, gamma=1.):
    return np.clip(255 * (image.astype(float) / 255) ** gamma * np.asarray(a) + np.asarray(b), 0, 255)


def _size(row):
    if "polygon" in row["kinds"]:
        return sum(o["area_share"] for o in row["objects"] if o["kind"] == "polygon")
    if "rain" in row["kinds"]:
        return row["rain_count"]
    if "disc" in row["kinds"]:
        return max((layer["radius"] for o in row["objects"] if o["kind"] == "disc"
                    for layer in o.get("layers", []) if not layer.get("full_frame")), default=0.)
    local = sum(o.get("area_share", o.get("length", 0) * o.get("width", 0)) * o["alpha"] for o in row["objects"])
    return float(local + np.mean(abs(np.asarray(row["global_a"]) - 1)) + np.mean(abs(np.asarray(row["global_b"]))) / 255)


def _ranks(n, strength):
    if strength == "medium":
        return n // 2, max(n // 2 + 1, 3 * n // 4)
    if strength == "high":
        return 3 * n // 4, n
    if strength == "extreme":
        return 9 * n // 10, n
    return 0, n


def _stronger(values, rng, strength):
    values = sorted(values)
    lo, hi = _ranks(len(values), strength)
    return float(values[int(rng.integers(lo, hi))])


def _extend_extreme(objects, rng):
    kind = objects[0]["kind"]
    if kind == "polygon":
        factor = rng.uniform(1.13, 1.25)
        for obj in objects:
            centre = np.asarray(obj["centre"])
            obj["contours"] = [(centre + factor * (np.asarray(c) - centre)).tolist() for c in obj["contours"]]
    elif kind == "disc":
        factor = rng.uniform(1.05, 1.12)
        for obj in objects:
            for layer in obj["layers"]:
                if not layer.get("full_frame"):
                    layer["radius"] *= factor
    elif kind == "rain":
        extras = round(len(objects) * rng.uniform(.10, .20))
        for index in rng.integers(len(objects), size=extras):
            objects.append(dict(objects[index], centre=rng.uniform(0, 1, 2).tolist()))


class TADamage:
    """Draws one measured TA damage of a chosen kind at a chosen strength (staff / high / extreme)."""

    def __init__(self, rows=None):
        if rows is None:
            with gzip.open(POOL, "rt", encoding="utf-8") as f:
                rows = json.load(f)
        self.groups = {}
        for row in rows:
            self.groups.setdefault(row["combination"], []).append(row)
        for group in self.groups.values():
            group.sort(key=_size)
        self.glare_by_washout = sorted(self.groups.get("disc", []), key=lambda row: sum(
            layer["alpha"] * layer["visible_area_share"] for obj in row["objects"] for layer in obj["layers"]))
        self.opacity = {kind: [float(np.median([o["alpha"] for o in row["objects"] if o["kind"] == kind]))
                               for row in rows if kind in row["kinds"]] for kind in ("polygon", "disc")}
        self.rain_lengths = [float(np.median([o["length"] for o in row["objects"] if o["kind"] == "rain" and o["length"] > 0]))
                             for row in rows if "rain" in row["kinds"]]

    def sample(self, rng, strength, kind):
        key = "global+rain" if kind == "rain" else kind
        group = self.glare_by_washout if key == "disc" and strength == "extreme" else self.groups[key]
        lo, hi = _ranks(len(group), strength)
        row = group[int(rng.integers(lo, hi))]
        objects = copy.deepcopy(row["objects"])
        if strength != "staff":
            for object_kind in ("polygon", "disc"):
                if object_kind not in row["kinds"]:
                    continue
                target = _stronger(self.opacity[object_kind], rng, strength)
                if strength == "extreme":
                    extra = rng.uniform(.14, .18) if object_kind == "polygon" else rng.uniform(.07, .11)
                    target = min(.995, target + extra)
                for obj in objects:
                    if obj["kind"] != object_kind:
                        continue
                    old = obj["alpha"]
                    obj["alpha"] = target
                    for layer in obj.get("layers", []):
                        layer["alpha"] = float(np.clip(layer["alpha"] * target / max(old, 1e-8), 0, 1))
        rain = [o for o in objects if o["kind"] == "rain"]
        if rain:
            angle = row.get("rain_angle", float(np.median([o["angle"] for o in rain])))
            length = (_stronger(self.rain_lengths, rng, strength) if strength != "staff"
                      else float(np.median([o["length"] for o in rain])))
            if strength == "extreme":
                length *= rng.uniform(1.02, 1.08)
            for obj in rain:
                obj.pop("contours", None)
                obj.update(angle=angle, length=length)
        if strength == "extreme":
            _extend_extreme(objects, rng)
        return row, objects

    def apply(self, rgb, rng, strength, kind):
        row, objects = self.sample(rng, strength, kind)
        h, w = rgb.shape[:2]
        for obj in objects:
            if obj["kind"] == "rain":
                centre = np.asarray(obj["centre"]) * [w, h]
                angle = np.radians(obj["angle"])
                vector = np.array([np.cos(angle), np.sin(angle)]) * max(1, obj["length"] * min(w, h) - 1) / 2
                obj["ends"] = (np.array([centre - vector, centre + vector]) / [w, h]).tolist()
                obj["width"] = 1 / min(w, h)
        base = _global_change(rgb, row["global_a"], row["global_b"], row["global_gamma"])
        return np.rint(np.clip(paint_objects(base, objects), 0, 255)).astype(np.uint8)


_SAMPLER = []


def sampler():
    if not _SAMPLER:
        _SAMPLER.append(TADamage())
    return _SAMPLER[0]


def ta_more(bgr, rng):
    """More TA-style damage on top of a (BGR) photo: see the module docstring."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    u = rng.random()
    if u < 0.5:
        kinds, strength = list(rng.permutation(FAMILIES)[:1 if u < 0.25 else 2]), "staff"
    else:
        kinds, strength = [FAMILIES[int(rng.integers(3))]], "high" if u < 0.75 else "extreme"
    for k in kinds:
        rgb = sampler().apply(rgb, rng, strength, str(k))
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
