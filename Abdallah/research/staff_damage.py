"""Empirical staff-damage sampler and outside-set builder. RGB uint8 images.

py -3.13 -m research.staff_damage --validate
py -3.13 -m research.staff_damage --outside
Always set PYTHONDONTWRITEBYTECODE=1. No classifier imports or scores.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np

from research.staff_damage_truth import (
    ROOT, RESULT, ORIGINAL, TRUTH, load_rows, measure, paint_objects,
    read, save, summary, write_rows,
)

SEED = 20261117


def global_change(image, a, b, gamma=1.):
    return np.clip(255*(image.astype(float)/255)**gamma*np.asarray(a)+np.asarray(b),0,255)


def draw_polygon(image, parameters):
    return paint_objects(image,[dict(parameters,kind="polygon")])


def draw_disc(image, parameters):
    return paint_objects(image,[dict(parameters,kind=parameters.get("kind","disc"))])


def draw_rain(image, parameters):
    return paint_objects(image,[dict(parameters,kind="rain")])


def severity(row):
    # A sorting measure only. The sampled parameters remain empirical joint records.
    local = sum(o.get("area_share",o.get("length",0)*o.get("width",0))*o["alpha"]
                for o in row["objects"])
    global_amount = np.mean(abs(np.asarray(row["global_a"])-1)) + np.mean(abs(np.asarray(row["global_b"])))/255
    return float(local+global_amount)


def size_measure(row):
    if "polygon" in row["kinds"]:
        return sum(o["area_share"] for o in row["objects"] if o["kind"]=="polygon")
    if "rain" in row["kinds"]:
        return row["rain_count"]
    if "disc" in row["kinds"]:
        return max((layer["radius"] for o in row["objects"] if o["kind"]=="disc"
                    for layer in o.get("layers",[]) if not layer.get("full_frame")),default=0.)
    return severity(row)


def stronger_sample(values,rng,strength):
    values=sorted(values)
    lo,hi = strength_ranks(len(values),strength)
    return float(values[int(rng.integers(lo,hi))])


def strength_ranks(n, strength):
    if strength == "medium":
        return n//2, max(n//2+1, 3*n//4)
    if strength == "high":
        return 3*n//4, n
    if strength == "extreme":
        return 9*n//10, n
    return 0, n


def extend_extreme(objects, rng):
    """Extend upper-tail templates without adding a different drawing operation."""
    kind = objects[0]["kind"]
    if kind == "polygon":
        factor = rng.uniform(1.13, 1.25)
        for obj in objects:
            centre = np.asarray(obj["centre"])
            obj["contours"] = [
                (centre + factor * (np.asarray(contour) - centre)).tolist()
                for contour in obj["contours"]
            ]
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


class StaffDamage:
    """Sample measured geometry templates and family combinations.

    staff: full measured frequency, including unchanged photos.
    medium: size/count and opacity ranks 50%-75% within each kind.
    high: size/count and opacity ranks 75%-100% within each kind.
    extreme: upper-decile templates with extra size, opacity or rain density.
    All sampling distributions come from the staff measurements.
    """

    def __init__(self, rows=None):
        self.rows = load_rows() if rows is None else rows
        self.weights=Counter(row["combination"] for row in self.rows)
        # Severe reconstruction failures do not provide trustworthy drawing parameters.
        # Keep the family frequencies from ALL pairs, but sample usable geometry only.
        self.usable=[row for row in self.rows if
                     ("rain" not in row["kinds"] or row["residual_rmse"]<=3) and
                     ("disc" not in row["kinds"] or
                      (row["residual_rmse"]<=8 and not any(o.get("geometry_unresolved") for o in row["objects"]))) ]
        usable_names={row["file_name"] for row in self.usable}
        self.calibration=dict(total_pairs=len(self.rows),usable_templates=len(self.usable),
                              excluded_by_family=dict(Counter(row["family"] for row in self.rows if row["file_name"] not in usable_names)),
                              family_frequencies=dict(self.weights),rain_max_rmse=3,glare_max_rmse=8)
        self.groups = {}
        for row in self.usable:
            self.groups.setdefault(row["combination"],[]).append(row)
        for group in self.groups.values():
            group.sort(key=size_measure)
        # A very large faint halo can leave a sign clear. For extreme glare,
        # select the strongest washout by integrating opacity over the frame.
        self.glare_by_washout = sorted(self.groups.get("disc", []), key=lambda row: sum(
            layer["alpha"] * layer["visible_area_share"]
            for obj in row["objects"] for layer in obj["layers"]
        ))
        self.opacity={kind:[float(np.median([o["alpha"] for o in row["objects"] if o["kind"]==kind]))
                            for row in self.usable if kind in row["kinds"]]
                      for kind in ("polygon","disc")}
        self.rain_lengths=[float(np.median([o["length"] for o in row["objects"] if o["kind"]=="rain" and o["length"]>0]))
                           for row in self.usable if "rain" in row["kinds"]]

    def sample(self, rng: np.random.Generator, strength="medium", *, kind=None):
        if strength not in ("staff","medium","high","extreme"):
            raise ValueError("strength must be staff, medium, high or extreme")
        if kind is None:
            keys = [k for k,g in self.groups.items()
                    if strength=="staff" or any(r["global_present"] or r["objects"] for r in g)]
            weights = np.array([self.weights[k] for k in keys],float)
            key = keys[int(rng.choice(len(keys),p=weights/weights.sum()))]
        else:
            key = "global+rain" if kind == "rain" else kind
        group = self.glare_by_washout if key == "disc" and strength == "extreme" else self.groups[key]
        lo,hi = strength_ranks(len(group),strength)
        row = group[int(rng.integers(lo,hi))]
        objects=copy.deepcopy(row["objects"])
        if strength!="staff":
            for object_kind in ("polygon","disc"):
                if object_kind not in row["kinds"]:
                    continue
                target=stronger_sample(self.opacity[object_kind],rng,strength)
                if strength=="extreme":
                    extra = rng.uniform(.14,.18) if object_kind=="polygon" else rng.uniform(.07,.11)
                    target = min(.995, target + extra)
                for obj in objects:
                    if obj["kind"]!=object_kind:
                        continue
                    old=obj["alpha"]
                    obj["alpha"]=target
                    for layer in obj.get("layers",[]):
                        layer["alpha"]=float(np.clip(layer["alpha"]*target/max(old,1e-8),0,1))
        rain=[o for o in objects if o["kind"]=="rain"]
        if rain:
            angle=row.get("rain_angle",float(np.median([o["angle"] for o in rain])))
            length=stronger_sample(self.rain_lengths,rng,strength) if strength!="staff" else float(np.median([o["length"] for o in rain]))
            if strength=="extreme":
                length *= rng.uniform(1.02, 1.08)
            for obj in rain:
                obj.pop("contours",None)
                obj.update(angle=angle,length=length)
        if strength=="extreme":
            extend_extreme(objects,rng)
        return dict(template=f"{row['class']}/{row['file_name']}",strength=strength,
                    combination=key,template_severity=severity(row),global_a=row["global_a"],
                    global_b=row["global_b"],global_gamma=row["global_gamma"],
                    objects=objects)

    def apply(self, image, rng: np.random.Generator, strength="medium", *, kind=None):
        record = self.sample(rng,strength,kind=kind)
        h,w=image.shape[:2]
        for obj in record["objects"]:
            if obj["kind"]=="rain":
                centre=np.asarray(obj["centre"])*[w,h]
                angle=np.radians(obj["angle"])
                vector=np.array([np.cos(angle),np.sin(angle)])*max(1,obj["length"]*min(w,h)-1)/2
                obj["ends"]=(np.array([centre-vector,centre+vector])/[w,h]).tolist()
                obj["width"]=1/min(w,h)
        base = global_change(image,record["global_a"],record["global_b"],record["global_gamma"])
        result = np.rint(np.clip(paint_objects(base,record["objects"]),0,255)).astype(np.uint8)
        return result,record


def validate(count=600):
    sampler = StaffDamage()
    rng = np.random.default_rng(SEED+1)
    originals = sorted(ORIGINAL.glob("[0-4]/*.png"))
    # Random training originals, independently of the selected damage template.
    selected = rng.choice(len(originals),size=min(count,len(originals)),replace=False)
    results = {}
    (RESULT/"generator_calibration.json").write_text(json.dumps(sampler.calibration,indent=2),encoding="utf-8")
    for mode in ("staff","medium_high"):
        rows,known = [],[]
        for j,idx in enumerate(selected):
            path = originals[int(idx)]
            strength = "staff" if mode=="staff" else ("medium" if j%2==0 else "high")
            generated,record = sampler.apply(read(path),rng,strength)
            measured,_ = measure(read(path),generated)
            measured = dict(file_name=path.name,**{"class":int(path.parent.name)},**measured)
            measured["combination"] = "+".join((["global"] if measured["global_present"] else [])+measured["kinds"]) or ("unchanged" if measured["identical"] else "unresolved")
            rows.append(measured)
            known.append(record)
            if (j+1)%200==0:
                print(f"Validation {mode} {j+1}/{len(selected)}",flush=True)
        stats = summary(rows)
        stats["known_object_photos"] = {kind:sum(any(o["kind"]==kind for o in r["objects"]) for r in known)
                                          for kind in ("polygon","disc","ring","rain")}
        stats["presence_recovery"] = {}
        for kind in ("polygon","disc","ring","rain"):
            actual = np.array([any(o["kind"]==kind for o in r["objects"]) for r in known])
            found = np.array([kind in r["kinds"] for r in rows])
            stats["presence_recovery"][kind] = dict(true_positive=int((actual&found).sum()),
                false_positive=int((~actual&found).sum()),false_negative=int((actual&~found).sum()))
        stats["parameter_quantiles"] = parameter_quantiles(rows)
        results[mode] = stats
        write_rows(RESULT/f"validation_{mode}.csv",rows)
    results["seed"] = SEED+1
    (RESULT/"validation.json").write_text(json.dumps(results,indent=2),encoding="utf-8")
    print(json.dumps(results,indent=2),flush=True)


def parameter_quantiles(rows):
    values = {}
    for row in rows:
        for obj in row["objects"]:
            for key in ("alpha","area_share","corners","convexity","radius","length","width","angle"):
                if key in obj:
                    values.setdefault(f"{obj['kind']}_{key}",[]).append(obj[key])
    return {key:np.percentile(items,[10,50,90]).tolist() for key,items in values.items()}


def outside():
    source = ROOT/"images/outside_tests/clean"
    target = ROOT/"images/outside_tests/damaged"
    if target.exists():
        raise FileExistsError("Refusing to overwrite outside_tests/damaged; inspect existing outputs first")
    sampler = StaffDamage()
    rng = np.random.default_rng(SEED)
    labels = list(csv.DictReader((source/"labels.csv").open(encoding="utf-8-sig")))
    assert len(labels)==2250
    strengths = np.array(["medium"]*1125+["high"]*1125)
    rng.shuffle(strengths)
    target.mkdir()
    records = []
    for i,(row,strength) in enumerate(zip(labels,strengths)):
        relative = Path(row["label"])/(Path(row["Filename"]).stem+".png")
        path = source/relative
        image = read(path)
        assert image.shape[:2] == (int(row["Height"]),int(row["Width"]))
        damaged,record = sampler.apply(image,rng,str(strength))
        assert not np.array_equal(image,damaged),f"Undamaged output: {relative}"
        output = target/relative
        save(output,damaged)
        records.append(dict(file_name=str(relative).replace("\\","/"),label=int(row["label"]),seed=SEED,
                            width=image.shape[1],height=image.shape[0],
                            clean_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            damaged_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),**record))
        if (i+1)%250==0:
            print(f"Outside {i+1}/{len(labels)}",flush=True)
    write_rows(target/"damage_record.csv",records)
    print(f"Wrote {len(records)} outside images, seed={SEED}",flush=True)


def verify_outside():
    """Read every output, replay every record, and repeat the seeded sampler."""
    source,target=ROOT/"images/outside_tests/clean",ROOT/"images/outside_tests/damaged"
    records=list(csv.DictReader((target/"damage_record.csv").open(encoding="utf-8")))
    labels=list(csv.DictReader((source/"labels.csv").open(encoding="utf-8-sig")))
    expected={f"{r['label']}/{Path(r['Filename']).stem}.png" for r in labels}
    actual={str(p.relative_to(target)).replace("\\","/") for p in target.glob("[0-4]/*.png")}
    assert expected==actual and len(records)==len(expected)==2250
    rng=np.random.default_rng(SEED)
    strengths=np.array(["medium"]*1125+["high"]*1125)
    rng.shuffle(strengths)
    sampler=StaffDamage()
    combinations={}
    sizes=0
    for i,(record,strength) in enumerate(zip(records,strengths)):
        path=Path(record["file_name"])
        clean,damaged=read(source/path),read(target/path)
        assert clean.shape==damaged.shape and not np.array_equal(clean,damaged),path
        assert hashlib.sha256((source/path).read_bytes()).hexdigest()==record["clean_sha256"],path
        assert hashlib.sha256((target/path).read_bytes()).hexdigest()==record["damaged_sha256"],path
        base=global_change(clean,json.loads(record["global_a"]),json.loads(record["global_b"]),float(record["global_gamma"]))
        replay=np.rint(np.clip(paint_objects(base,json.loads(record["objects"])),0,255)).astype(np.uint8)
        assert np.array_equal(replay,damaged),f"Record replay failed: {path}"
        repeat,repeat_record=sampler.apply(clean,rng,str(strength))
        assert np.array_equal(repeat,damaged),f"Seed repeat failed: {path}"
        assert repeat_record["template"]==record["template"] and record["strength"]==strength
        combinations[record["combination"]]=combinations.get(record["combination"],0)+1
        sizes+=(target/path).stat().st_size
        if (i+1)%500==0:
            print(f"Verified {i+1}/{len(records)}",flush=True)
    result=dict(photos=len(records),all_changed=True,dimensions_preserved=True,
                all_records_replay_exactly=True,seed_repeat_exact=True,clean_hashes_match=True,
                strengths=dict(medium=1125,high=1125),combinations=combinations,png_bytes=sizes,
                truth_sha256=hashlib.sha256(TRUTH.read_bytes()).hexdigest())
    (target/"verification.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate",action="store_true")
    parser.add_argument("--outside",action="store_true")
    parser.add_argument("--verify-outside",action="store_true")
    parser.add_argument("--count",type=int,default=600)
    args = parser.parse_args()
    if args.validate:
        validate(args.count)
    if args.outside:
        outside()
    if args.verify_outside:
        verify_outside()
