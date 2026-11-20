"""Build and check the labelled outside-test stress sets without using a classifier."""

import argparse
import csv
import gzip
import io
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from research.staff_damage import StaffDamage, global_change
from research.staff_damage_truth import ROOT, measure, paint_objects, read, save

OUTSIDE = ROOT / "images/outside_tests"
TRAINING = ROOT / "images/training_set"
KINDS = ("polygon", "disc", "rain")
STRENGTHS = ("medium", "high", "extreme")
CORNERS = ("corner_mild", "corner_strong")
DAMAGE_SEED = 20261120
CORNER_SEED = 20261121
SHEET_SEED = 20261122
DIRECTIONS = {
    "top_left": (-1, -1), "top_right": (1, -1),
    "bottom_left": (-1, 1), "bottom_right": (1, 1),
    "left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1),
}


def image_paths():
    with (OUTSIDE / "clean/labels.csv").open(encoding="utf-8-sig") as stream:
        paths = {
            Path(row["label"]) / (Path(row["Filename"]).stem + ".png"):
            (int(row["Height"]), int(row["Width"]), 3)
            for row in csv.DictReader(stream)
        }
    assert len(paths) == 2250
    return dict(sorted(paths.items()))


def variants():
    for kind in KINDS:
        for strength in STRENGTHS:
            yield OUTSIDE / "by_kind" / f"{kind}_{strength}", "clean", kind, strength
    for strength in CORNERS:
        for source in ("clean", "damaged"):
            yield OUTSIDE / "corner" / strength / source, source, "corner", strength


def feather_weight(distance, width):
    weight = np.clip((distance - 1) / width, 0, 1)
    return (weight**2 * (3 - 2 * weight))[..., None]


def corner_copy(image, rng, strength):
    h, w = image.shape[:2]
    strong = strength == "corner_strong"
    location = str(rng.choice(tuple(DIRECTIONS)[:4] if strong else tuple(DIRECTIONS)))
    direction = np.array(DIRECTIONS[location])
    frame = np.array([w, h])
    while True:
        scale = float(rng.uniform(.55, .75) if strong else rng.uniform(.85, .95))
        size = np.rint(scale * frame).astype(int)
        free = frame - size
        if strong:
            gap = np.rint(rng.uniform(0, .02, 2) * frame).astype(int)
            origin = np.where(direction < 0, gap, free - gap)
        else:
            # A large inset and a small translation cannot be chosen independently.
            shift = rng.uniform(.05, .10) * direction / np.linalg.norm(direction)
            origin = np.rint(free / 2 + frame * shift).astype(int)
        actual_shift = (origin - free / 2) / frame
        if strong or (np.all((0 <= origin) & (origin <= free))
                      and .05 <= np.linalg.norm(actual_shift) <= .10):
            break

    x, y = map(int, origin)
    rw, rh = map(int, size)
    right, bottom = w - rw - x, h - rh - y
    core = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA)
    extended = cv2.copyMakeBorder(core, y, bottom, x, right, cv2.BORDER_REPLICATE)
    short = min(h, w)
    sigma = round(max(.8, .025 * short), 4)
    far_sigma = round((.14 if strong else .075) * short, 4)
    feather = round(max(2., .045 * short), 4)
    far_feather = round(max(4., .18 * short), 4)
    blurred = cv2.GaussianBlur(extended, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    farther = cv2.GaussianBlur(extended, (0, 0), far_sigma, borderType=cv2.BORDER_REPLICATE)
    dx = np.maximum.reduce([x - np.arange(w), np.arange(w) - (x + rw - 1), np.zeros(w)])
    dy = np.maximum.reduce([y - np.arange(h), np.arange(h) - (y + rh - 1), np.zeros(h)])
    distance = np.hypot(dx, dy[:, None])
    # Replicated rows and columns can become bands across a wide margin.
    # Increase background smoothing with distance while keeping the seam intact.
    far_weight = feather_weight(distance, far_feather)
    soft = blurred + far_weight * (farther.astype(float) - blurred)
    result = np.rint(extended + feather_weight(distance, feather) * (soft - extended)).astype(np.uint8)
    return result, dict(scale=round(scale, 6), shift_x=round(float(actual_shift[0]), 6),
                        shift_y=round(float(actual_shift[1]), 6), position=location,
                        sigma_px=sigma, far_sigma_px=far_sigma, feather_px=feather,
                        far_feather_px=far_feather, x=x, y=y, width=rw, height=rh)


def damage_copy(image, rng, sampler, kind, strength):
    result, record = sampler.apply(image, rng, strength, kind=kind)
    objects = record["objects"]
    params = {"staff_template": record["template"]}
    probe = np.full_like(image, 128)
    footprint = np.any(abs(paint_objects(probe, objects) - 128) > 1e-8, axis=2)
    base = np.rint(global_change(image, record["global_a"], record["global_b"])).astype(np.uint8)
    assert {obj["kind"] for obj in objects} == {kind}
    assert np.array_equal(result[~footprint], base[~footprint])
    assert np.any(result[footprint] != base[footprint]), "No visible local damage"
    if kind == "rain":
        rain = objects[0]
        params.update(streaks=len(objects), length=round(rain["length"], 6),
                      angle_deg=round(rain["angle"], 4), width_px=1,
                      brightness=record["global_a"][0], blur_px=rain["blur_px"],
                      additive_step=rain["additive_step"], clip_max=rain["clip_max"])
    else:
        params["alpha"] = round(max(obj["alpha"] for obj in objects), 6)
        if kind == "disc":
            params["radius"] = round(max(
                layer["radius"] for obj in objects for layer in obj["layers"]
                if not layer.get("full_frame")
            ), 6)
    params["footprint_share"] = round(float(footprint.mean()), 6)
    return result, params


def render(image, seed, sampler, kind, strength):
    rng = np.random.default_rng(seed)
    if kind == "corner":
        return corner_copy(image, rng, strength)
    return damage_copy(image, rng, sampler, kind, strength)


def seed_for(index, kind, strength):
    if kind == "corner":
        return CORNER_SEED + 10000 * CORNERS.index(strength) + index
    return DAMAGE_SEED + 10000 * (3 * KINDS.index(kind) + STRENGTHS.index(strength)) + index


def write_records(path, rows):
    with path.open("wb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def build(sampler, paths, selected_variants):
    for folder, source, kind, strength in selected_variants:
        records = []
        for index, (relative, shape) in enumerate(paths.items()):
            image = read(OUTSIDE / source / relative)
            assert image.shape == shape, relative
            seed = seed_for(index, kind, strength)
            result, params = render(image, seed, sampler, kind, strength)
            assert result.shape == shape and not np.array_equal(result, image), relative
            save(folder / relative, result)
            records.append(dict(file_name=relative.as_posix(), seed=seed, **params))
        write_records(folder / "parameters.csv.gz", records)
        print(f"Built {folder.relative_to(OUTSIDE)}: {len(records)} PNGs", flush=True)


def add_tile(canvas, draw, path, x, y, caption):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((121, 114), Image.Resampling.LANCZOS)
        gain = min(121 / image.width, 114 / image.height)
        image = image.resize((round(image.width * gain), round(image.height * gain)),
                             Image.Resampling.NEAREST if gain >= 1.8 else Image.Resampling.LANCZOS)
        canvas.paste(image, (x + (132 - image.width) // 2, y + (114 - image.height) // 2))
    draw.text((x + 5, y + 116), caption, fill="#d9e1eb")


def sheets(sampler, paths, selected_variants):
    dest = OUTSIDE / "sheets"
    dest.mkdir(exist_ok=True)
    rng = np.random.default_rng(SHEET_SEED)
    examples = {}
    for kind in KINDS:
        staff = [row for row in sampler.rows if kind in row["kinds"]]
        examples[kind] = rng.choice(staff, 6, replace=False)
    names = list(paths)
    selected = [names[index] for index in rng.choice(len(paths), 24, replace=False)]
    for folder, source, kind, strength in selected_variants:
        has_staff = kind in KINDS
        title = folder.relative_to(OUTSIDE).as_posix()
        canvas = Image.new("RGB", (800, 40 + 136 * (4 + has_staff)), "#18202a")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 8), title, fill="white")
        draw.text((12, 22), "First row: real staff examples" if has_staff else f"Source: {source}",
                  fill="#d9e1eb")
        if has_staff:
            for col, row in enumerate(examples[kind]):
                name = row["file_name"]
                add_tile(canvas, draw, TRAINING / str(row["class"]) / name, col * 132, 40, Path(name).stem)
        for index, relative in enumerate(selected):
            add_tile(canvas, draw, folder / relative, (index % 6) * 132,
                     40 + (index // 6 + has_staff) * 136, relative.as_posix())
        canvas.save(dest / (title.split("/", 1)[1].replace("/", "_") + ".png"), optimize=True)


def measurements(row, kind):
    objects = [obj for obj in row["objects"] if obj["kind"] == kind]
    if not objects:
        return {}
    if kind == "polygon":
        return {"Coverage (%)": 100 * sum(obj["area_share"] for obj in objects),
                "Opacity": max(obj["alpha"] for obj in objects)}
    if kind == "disc":
        bright_area = sum(layer.get("visible_area_share", obj["area_share"])
                          for obj in objects for layer in obj.get("layers", [])
                          if layer["alpha"] >= .5)
        return {"Coverage (%)": 100 * max(obj["area_share"] for obj in objects),
                "Coverage at opacity ≥ 0.5 (%)": 100 * bright_area,
                "Radius / short side": max(obj["radius"] for obj in objects),
                "Opacity": max(obj["alpha"] for obj in objects)}
    return {"Visible streak count": row["rain_count"],
            "Median streak length / short side": np.median([obj["length"] for obj in objects]),
            "Median streak width / short side": np.median([obj["width"] for obj in objects]),
            "Brightness multiplier": np.mean(row["global_a"])}


def check_corner(image, output, params):
    x, y, w, h = (params[key] for key in ("x", "y", "width", "height"))
    assert 0 <= x <= image.shape[1] - w and 0 <= y <= image.shape[0] - h
    core = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    assert np.array_equal(output[y:y+h, x:x+w], core), "Blur reached the resized photo"
    # The first row/column of the extension has zero blur and exactly matches the seam.
    if x:
        assert np.array_equal(output[y:y+h, x-1], core[:, 0])
    if x+w < image.shape[1]:
        assert np.array_equal(output[y:y+h, x+w], core[:, -1])
    if y:
        assert np.array_equal(output[y-1, x:x+w], core[0])
    if y+h < image.shape[0]:
        assert np.array_equal(output[y+h, x:x+w], core[-1])


def check(sampler, paths):
    stats = {}
    for folder, source, kind, strength in variants():
        expected = set(paths)
        assert {p.relative_to(folder) for p in folder.rglob("*.png")} == expected, folder
        with gzip.open(folder / "parameters.csv.gz", "rt", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(expected) and {Path(row["file_name"]) for row in rows} == expected
        recovered, fitted, issues = [], [], Counter()
        for index, (relative, shape) in enumerate(paths.items()):
            clean = read(OUTSIDE / "clean" / relative)
            image = clean if source == "clean" else read(OUTSIDE / source / relative)
            output = read(folder / relative)
            assert output.shape == shape and np.any(output != clean) and np.any(output != image), relative
            seed = seed_for(index, kind, strength)
            replay, params = render(image, seed, sampler, kind, strength)
            assert np.array_equal(replay, output), relative
            assert rows[index] == {key: str(value) for key, value in
                                   dict(file_name=relative.as_posix(), seed=seed, **params).items()}
            if kind == "corner":
                check_corner(image, output, params)
            else:
                measured, _ = measure(clean, output)
                values = measurements(measured, kind)
                if values:
                    recovered.append(values)
                    issues["unresolved glare geometry"] += sum(
                        bool(obj.get("geometry_unresolved")) for obj in measured["objects"]
                    )
                else:
                    issues["kind missed"] += 1
                fitted.append(params)
            if (index + 1) % 750 == 0 and kind != "corner":
                print(f"Measured {folder.name}: {index+1}/{len(paths)}", flush=True)
        if kind != "corner":
            stats[kind, strength] = recovered, fitted, issues
        print(f"Checked {folder.relative_to(OUTSIDE)}: {len(rows)} PNGs and records", flush=True)
    write_measurement_report(sampler, stats)


def quantiles(values):
    return " / ".join(f"{value:.3g}" for value in np.percentile(values, [50, 90]))


def write_measurement_report(sampler, stats):
    lines = [
        "# Damage measurements", "",
        "Each cell shows median / 90th percentile. Part A was run on every saved damage PNG "
        "and its clean original. Staff values use the original paired measurements in "
        "[the truth CSV](../../research/results/staff_damage_truth.csv).",
        "Values are per photo, conditional on recovering the family. Coverage is of the frame. "
        "Glare radius can be a lower bound when the image edge hides the disc boundary. "
        "Visible rain components can merge, split, or disappear through saturation.", "",
    ]
    for kind in KINDS:
        staff = [measurements(row, kind) for row in sampler.rows if kind in row["kinds"]]
        recovered = [stats[kind, strength][0] for strength in STRENGTHS]
        lines.extend([f"## {kind.title()}", "",
                      "| Parameter | Staff | Medium | High | Extreme |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for metric in staff[0]:
            cells = [quantiles([row[metric] for row in group]) for group in [staff, *recovered]]
            lines.append("| " + " | ".join([metric, *cells]) + " |")
        recovered_counts = [f"{len(group):,} / 2,250" for group in recovered]
        lines += ["| Photos measured in family | " + " | ".join([f"{len(staff):,}", *recovered_counts]) + " |", ""]
        if kind == "disc":
            unresolved = [stats[kind, strength][2]["unresolved glare geometry"] for strength in STRENGTHS]
            lines += [f"Part A used a full-frame fallback on {unresolved[0]}, {unresolved[1]} and "
                      f"{unresolved[2]} glare copies at medium, high and extreme strength, respectively.", ""]
        if kind == "rain":
            lines += ["Rain keeps the staff's 3×3 box blur on the streak mask, additive step of "
                      "21.675 per covered kernel pixel, and 217 highlight cap.", ""]
        fitted = [stats[kind, strength][1] for strength in STRENGTHS]
        fields = {"polygon": ("footprint_share", "alpha"), "disc": ("radius", "alpha"),
                  "rain": ("streaks", "length", "footprint_share")}[kind]
        lines += ["Applied parameters from the generator records.", "",
                  "| Parameter | Medium | High | Extreme |", "| --- | ---: | ---: | ---: |"]
        for field in fields:
            cells = [quantiles([row[field] for row in group]) for group in fitted]
            lines.append("| " + " | ".join([field, *cells]) + " |")
        lines.append("")
    (OUTSIDE / "damage_measurements.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not (args.build or args.check):
        parser.error("Specify --build, --check, or both")
    cv2.setNumThreads(1)
    sampler = StaffDamage()
    paths = image_paths()
    if args.build:
        selected = list(variants())
        build(sampler, paths, selected)
        sheets(sampler, paths, selected)
    if args.check:
        check(sampler, paths)
