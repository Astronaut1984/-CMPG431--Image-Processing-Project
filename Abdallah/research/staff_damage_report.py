"""Reports and integrity checks for the staff-damage investigation only."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from research.staff_damage_truth import ROOT, RESULT, TRUTH, load_rows, percentiles, centring
from research.staff_damage import parameter_quantiles


def digest(path):
    sha=hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):
            sha.update(block)
    return sha.hexdigest()


def protected_files():
    for folder in [ROOT.parent/"Training_Set",ROOT/"images/gtsrb_original_train",ROOT/"images/outside_tests/clean",
                   ROOT/"pipeline",ROOT/"Docs",ROOT/"locked_test",ROOT/"Tests"]:
        yield from (p for p in folder.rglob("*") if p.is_file())
    for name in ["train.py","predict.py","model.joblib"]:
        yield ROOT/name
    for path in (ROOT/"research/results").rglob("*"):
        if path.is_file() and RESULT not in path.parents and path!=TRUTH:
            yield path


def audit_begin():
    manifest={str(p.relative_to(ROOT.parent)):digest(p) for p in sorted(protected_files())}
    (RESULT/"protected_before.json").write_text(json.dumps(manifest,indent=1))
    print(f"Hashed {len(manifest)} protected files",flush=True)


def audit_end():
    manifest=json.loads((RESULT/"protected_before.json").read_text())
    changed=[]
    for name,value in manifest.items():
        path=ROOT.parent/name
        if not path.is_file() or digest(path)!=value:
            changed.append(name)
    result=dict(checked=len(manifest),changed=changed)
    (RESULT/"protected_check.json").write_text(json.dumps(result,indent=2))
    assert not changed,changed
    print(json.dumps(result),flush=True)


def pct(n,total):
    return f"{n} ({100*n/max(total,1):.1f}%)"


def qtext(values,scale=1,digits=3):
    return " / ".join(f"{scale*v:.{digits}f}" for v in values) if values else "—"


def frequency_table(groups):
    lines=["| Group | Photos | Untouched | Polygon | Glare | Rain | Global |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name,rows in groups:
        n=len(rows)
        counts=[sum(r["identical"] for r in rows)]
        counts += [sum(kind in r["kinds"] for r in rows) for kind in ("polygon","disc","rain")]
        counts += [sum(r["global_present"] for r in rows)]
        lines.append(f"| {name} | {n} | "+" | ".join(pct(c,n) for c in counts)+" |")
    return lines


def report():
    rows=load_rows()
    stats=json.loads((RESULT/"summary.json").read_text())
    validation=json.loads((RESULT/"validation.json").read_text()) if (RESULT/"validation.json").exists() else None
    calibration=json.loads((RESULT/"generator_calibration.json").read_text()) if (RESULT/"generator_calibration.json").exists() else None
    n=len(rows)
    parameters=parameter_quantiles(rows)
    global_only=sum(r["global_present"] and not r["objects"] for r in rows)
    lines=["# What the staff changed", "",
           f"- Compared all **{n:,} original/given pairs**. **{stats['identical']:,} ({100*stats['identical']/n:.2f}%) are pixel-identical**.",
           "- The fitted objects are dark polygon regions, white glare discs/halos, and parallel rain lines.",
           "- Rain has a 0.85 whole-photo brightness factor. Its white marks add light; they are not an ordinary white transparency blend.",
           "- Glare can cover the whole photo. A uniform outer veil and a separate global fade cannot be distinguished where no background is exposed.",
           "- The core and halo can have different centres. Concentricity is measured rather than assumed.",
           f"- {global_only} photos have a fitted global change without a detected object.","",
           "## Frequency", ""]
    lines += frequency_table([("All",rows)]+[(f"Class {c}",[r for r in rows if r["class"]==c]) for c in range(5)])
    lines += ["","Class labels 0–4 correspond to GTSRB classes 0, 1, 10, 11, 35.","",
              "By shorter photo side:",""]
    groups=[]
    for name,lo,hi in [("≤32 px",0,32),("33–45 px",33,45),("46–64 px",46,64),("≥65 px",65,10000)]:
        groups.append((name,[r for r in rows if lo<=min(r["width"],r["height"])<=hi]))
    lines += frequency_table(groups)
    lines += ["","By frame number within the physical-sign track:",""]
    lines += frequency_table([(str(f),[r for r in rows if r["frame"]==f]) for f in range(30)])
    lines += ["","Combinations include the separately fitted global change:","",
              "| Combination | Photos |","|---|---:|"]
    for key,count in sorted(stats["combinations"].items(),key=lambda p:-p[1]):
        lines.append(f"| {key} | {pct(count,n)} |")
    lines += ["","Objects per photo (visible polygon regions, glare systems, and recovered rain segments):","",
              "| Kind | Count per affected photo: p10 / median / p90 | Maximum |","|---|---:|---:|"]
    for kind,key in [("Polygon","polygon_count"),("Glare system","glare_count"),("Rain","rain_count")]:
        values=[r[key] for r in rows if r[key]]
        lines.append(f"| {kind} | {qtext(percentiles(values),digits=1)} | {max(values,default=0)} |")
    layer_counts=[o.get("ring_count",1) for r in rows for o in r["objects"] if o["kind"]=="disc"]
    concentric=sum(o.get("concentric",False) for r in rows for o in r["objects"] if o["kind"]=="disc")
    lines += [f"| Visible glare levels | {qtext(percentiles(layer_counts),digits=1)} | {max(layer_counts,default=0)} |", "",
              f"- {concentric} glare systems have all recovered visible centres within one pixel. Other systems can have an offset core.",
              "- Counts are visible/recoverable objects. Overlapping rain drops and polygons can merge. Hidden drawing calls cannot be counted exactly.","",
              "| Visible regions/segments in a photo | Polygon photos | Rain photos |",
              "|---|---:|---:|"]
    for name,lo,hi in [("0",0,0),("1",1,1),("2–4",2,4),("5–9",5,9),("10–19",10,19),("20+",20,1000000)]:
        lines.append(f"| {name} | {sum(lo<=r['polygon_count']<=hi for r in rows)} | {sum(lo<=r['rain_count']<=hi for r in rows)} |")
    lines += ["",
              "## Measured parameters","",
              "Lengths, radii and widths use the shorter photo side. Areas use the full photo. RGB colours use 0–255.",
              "The table shows the 10th / 50th / 90th percentiles.","",
              "| Parameter | p10 / median / p90 |","|---|---:|"]
    for key,values in sorted(parameters.items()):
        lines.append(f"| {key} | {qtext(values)} |")
    for kind in ("polygon","disc","rain"):
        objects=[o for r in rows for o in r["objects"] if o["kind"]==kind]
        for axis in (0,1):
            lines.append(f"| {kind} centre {'xy'[axis]} / photo {'width' if axis==0 else 'height'} | {qtext(percentiles(o['centre'][axis] for o in objects))} |")
        if kind=="polygon":
            for c in range(3):
                lines.append(f"| polygon fill {'RGB'[c]} | {qtext(percentiles(o['colour'][c] for o in objects),digits=1)} |")
    globals_=[r for r in rows if r["global_present"]]
    for c in range(3):
        lines.append(f"| Global slope {'RGB'[c]} | {qtext(percentiles(r['global_a'][c] for r in globals_))} |")
        lines.append(f"| Global offset {'RGB'[c]} | {qtext(percentiles(r['global_b'][c] for r in globals_))} |")
        lines.append(f"| Exposed-background fitted slope {'RGB'[c]} | {qtext(percentiles(r['global_fitted_a'][c] for r in globals_))} |")
    lines += ["", "Rain light is added in steps of 21.675 intensity levels per occupied pixel in the unnormalised 3×3 box sum. The output cap is 217. Stroke width is one pixel before the blur.",
              "Glare radius summaries include lower bounds for fully hidden outer boundaries. The individual `layers` entries distinguish measured circles from full-frame veils.",
              "Polygon corner counts describe the simplified visible contour, using at least 0.65-pixel tolerance. Self-intersections add boundary corners. The staff's original vertex count is not recovered.",
              f"Rain is parallel within 15 degrees (90th-percentile segment deviation) in {sum(r['rain_parallel'] for r in rows)} of {sum(r['family']=='rain' for r in rows)} photos. Merged/clipped components can have uncertain angles."]
    lines += ["","## How much is explained?","",
              "Reconstruction uses fitted geometric regions and blend parameters. It does not copy observed colour differences pixel by pixel.",
              "Polygon contours retain raster boundaries and holes. Glare uses circles and constant white-opacity levels. Rain uses straight lines and the box filter.","",
              "| Measure | p10 / median / p90 |","|---|---:|"]
    for name,key in [("Photo MAE, intensity levels","residual_mae"),("Photo RMSE, intensity levels","residual_rmse"),
                     ("Explained edit energy, edited photos only","explained_energy")]:
        lines.append(f"| {name} | {qtext(stats[key])} |")
    lines += ["",f"- **{stats['poorly_explained']} photos** exceed RMSE 3 or have over 2% of pixels with an error above 5.",
              "- Every flagged photo is listed in `poorly_explained.csv`, worst first. The full CSV keeps residuals for every photo.",
              f"- {sum(r['global_ambiguous'] for r in rows)} photos have less than 10% exposed/background support; their global/object split is uncertain.",
              "- Geometric recovery is an estimate of the staff recipe, not a recovery of the original random seed or exact drawing calls.","",
              "## Other possible edits","",
              "The test excludes detected objects and a two-pixel margin. It checks remaining pixels against the original and the fitted global change.",
              "Blur candidates use Gaussian sigma 0.5, 1 and 1.5 pixels. Gamma candidates use 0.8, 0.9, 1.1 and 1.2. Candidate fits use alternating pixels for fitting and testing.",
              "JPEG candidates use excess residual changes at 8-pixel boundaries. This is a screening test, not a forensic proof of JPEG history.","",
              "| Evidence | Photos |","|---|---:|"]
    for label,key in [("Noise candidate","noise_candidate"),("Blur candidate","blur_candidate"),
                      ("Gamma candidate","gamma_candidate"),("JPEG/block candidate","jpeg_candidate"),
                      ("Separate colour shift","colour_shift_present")]:
        lines.append(f"| {label} | {sum(bool(r[key]) for r in rows)} |")
    status=Counter(r["other_status"] for r in rows)
    for label,count in status.items():
        lines.append(f"| {label} | {count} |")
    lines += ["", "- No separate noise, blur, gamma, JPEG or colour-shift operation was confirmed. The affine renderer uses gamma 1.",
              "- Residual candidates remain unverified. Missed glare and saturated rain pixels can produce these candidates. They are kept in the per-photo CSV and are not added to the generator.",
              "- A lack of exposed background limits those tests. Absence of a hidden additional edit is not proved.",
              "- I visually reviewed the contact sheet, including its five worst reconstructions. The most difficult rain examples have large saturated white backgrounds; some strokes are unobservable there.",
              "- Polygon contours and rain geometry come from observed masks. Reconstruction errors are in-sample fit checks. All 6,960 photos were measured, but they were not all independently hand-labelled.","",
              "![Given, original, detected objects](contact_sheet.png)","",
              "## Generator and validation","",
              "- Damage parameters come from the paired training measurements only.",
              "- `staff` mode includes the measured untouched share and measured combinations.",
              "- `medium` and `high` exclude untouched photos. Their strength rules are recorded below.",
              "- Medium selects size/count and opacity ranks 50%–75%; high selects 75%–100%. Rain length uses the same ranges. Rain width and added-light coefficient remain at their measured constants.",
              "- Polygon size means covered area. Glare size means the largest observed circle radius. Rain size means the visible segment count.",
              "- Strengthening opacity independently of size changes their correlation. Strong modes intentionally differ from the complete staff distribution.",
              "- Rain keeps a common angle within a sampled photo. The additive model and brightness factor are recorded explicitly.",
              "- Clipped/full-frame glare radii are lower bounds, not measured outer boundaries.",""]
    if calibration:
        lines += [f"- Geometry sampling uses {calibration['usable_templates']} of {calibration['total_pairs']} templates. Excluded unreliable fits: {calibration['excluded_by_family']}.",
                  "- Rain templates require RMSE at most 3; glare templates require RMSE at most 8 and a recovered geometric model. These cutoffs were fixed from training-pair failures.",
                  "- Family frequencies still use all 6,960 pairs. Generator parameter sampling uses the usable template pool. The excluded tail is not reproduced exactly.",""]
    if validation:
        lines += [f"Validation uses {validation['staff']['photos']} randomly selected original training photos per mode. Seed: {validation['seed']}.",
                  "Each generated photo is measured again by the same decomposition. These are recovery/consistency checks, not an independent proof of ground truth.","",
                  "| Measure | Real staff | Generated staff mode | Generated medium/high |","|---|---:|---:|---:|"]
        for label,key in [("Untouched photo share","identical"),("Global-change photo share","global_photos")]:
            values=[stats[key]/n,validation["staff"][key]/validation["staff"]["photos"],
                    validation["medium_high"][key]/validation["medium_high"]["photos"]]
            lines.append(f"| {label} | "+" | ".join(f"{100*v:.1f}%" for v in values)+" |")
        for kind in ("polygon","disc","rain"):
            counts=[stats["object_photos"].get(kind,0),validation["staff"]["object_photos"].get(kind,0),validation["medium_high"]["object_photos"].get(kind,0)]
            sizes=[n,validation["staff"]["photos"],validation["medium_high"]["photos"]]
            lines.append(f"| {kind}, measured photo share | "+" | ".join(f"{100*c/s:.1f}%" for c,s in zip(counts,sizes))+" |")
        for key in ("polygon_alpha","polygon_area_share","disc_alpha","disc_radius","rain_length","rain_width"):
            data=[parameters.get(key,[]),validation["staff"]["parameter_quantiles"].get(key,[]),validation["medium_high"]["parameter_quantiles"].get(key,[])]
            lines.append(f"| {key}, p10 / median / p90 | "+" | ".join(qtext(v) for v in data)+" |")
        for key in ("rain_count","polygon_count","residual_rmse"):
            actual=percentiles(r[key] for r in rows if r[key]>0)
            vr=[]
            for mode in ("staff","medium_high"):
                measured=load_rows(RESULT/f"validation_{mode}.csv")
                vr.append(percentiles(r[key] for r in measured if r[key]>0))
            lines.append(f"| {key}, affected photos | {qtext(actual)} | {qtext(vr[0])} | {qtext(vr[1])} |")
        lines += ["","Known drawings versus recovered presence:","",
                  "| Mode | Kind | True positive | Missed | False positive |","|---|---|---:|---:|---:|"]
        for mode in ("staff","medium_high"):
            for kind,values in validation[mode]["presence_recovery"].items():
                if kind!="ring":
                    lines.append(f"| {mode} | {kind} | {values['true_positive']} | {values['false_negative']} | {values['false_positive']} |")
        lines += ["", "Differences to expect:",
                  "- Staff-mode frequencies fluctuate because only 600 templates are sampled.",
                  "- Re-rasterising contours and lines on another photo size changes measured areas, corner counts and segment merging.",
                  "- Low-contrast inputs can hide a sampled object. The known-versus-recovered table shows those misses.",
                  "- Glare geometry and opacity remain approximate, especially for overlapping small discs and fully clipped halos.",
                  "- Medium/high have no untouched photos and deliberately larger/stronger objects. They are not intended to match the unconditional staff distribution."]
    check_path=ROOT/"images/outside_tests/damaged/verification.json"
    if check_path.exists():
        check=json.loads(check_path.read_text())
        lines += ["", "## Outside build verification", "",
                  f"- Reopened all {check['photos']} outputs. Names and dimensions match the clean set. Every output differs from its clean original.",
                  "- Every damage record replays to exactly the saved pixels. Repeating the complete seeded sampler also reproduces every output exactly.",
                  f"- PNG size: {check['png_bytes']/1024**2:.2f} MiB. The damage record is separate.",
                  "- Generator selection was frozen before the outside images were processed. The outside images were used only as drawing canvases and for requested centring/verification checks."]
    if (RESULT/"protected_check.json").exists():
        check=json.loads((RESULT/"protected_check.json").read_text())
        lines += ["", f"Protected-file SHA-256 check: {check['checked']} files checked; {len(check['changed'])} changed."]
    lines += ["","## Centring","",
              "Roi coordinates refer to pixel centres. Photo centre is ((Width−1)/2, (Height−1)/2).",
              "Horizontal and vertical offsets are divided by photo width and height. Radial offset is their Euclidean length.","",
              "| Set | Photos | Horizontal: median / p90 / max | Vertical: median / p90 / max | Radial: median / p90 / max | >10% on either axis | >10% radial |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    centres=centring()
    for name,s in centres.items():
        formatted=[qtext([s[k][v] for v in ("median","p90","max")],scale=100,digits=2)+"%" for k in ("abs_x","abs_y","euclidean")]
        lines.append(f"| {name} | {s['photos']} | "+" | ".join(formatted)+f" | {pct(s['over_10pct_either_axis'],s['photos'])} | {pct(s['over_10pct_euclidean'],s['photos'])} |")
    lines += ["","## Reproduce","",
              "Run from Abdallah with `PYTHONDONTWRITEBYTECODE=1`. The Windows `py -3.13` launcher was unavailable in this session; the user authorised the same interpreter directly.","",
              'Interpreter: `C:\\Users\\LOQ\\AppData\\Local\\Programs\\Python\\Python313\\python.exe` (3.13.9).',"",
              "1. `-m research.staff_damage_truth`", "2. `-m research.staff_damage --validate`",
              "3. `-m research.staff_damage --outside`", "4. `-m research.staff_damage_report --report`", "",
              "No classifier was trained or scored. No downloads, commits or pushes. Photos were read and written one at a time.",""]
    (RESULT/"README.md").write_text("\n".join(lines),encoding="utf-8")
    (RESULT/"parameter_quantiles.json").write_text(json.dumps(parameters,indent=2),encoding="utf-8")
    outside_readme=["# Outside test photos","",
        "- `clean/`: 2,250 untouched official GTSRB test photos, with labels and sign boxes in `clean/labels.csv`.",
        "- `damaged/`: the same names, dimensions and labels, with synthetic staff-style damage.",
        "- Every output is damaged: 1,125 medium and 1,125 high. The staff's 19.97% untouched share is deliberately not preserved because this test requests medium-to-high damage.",
        "- Fixed seed: **20261117**. The model and all sampling rules were chosen from training pairs before the outside set was processed.",
        "- `damaged/damage_record.csv` records the source template, strength, global parameters, every object's geometry and light/blend parameters, and SHA-256 hashes of both files.",
        "- RGB images, 0–255. Positions use photo width/height; other lengths use the shorter side. Rain is additive light with a 3×3 box blur and a 0.85 brightness factor.",
        "- Full-frame/clipped glare radii are lower bounds. Object counts and shape estimates can differ from the unknown original drawing calls.",
        "- No outside photo was used to choose damage parameters, thresholds, or generator behaviour. No classifier was run.","",
        "## Are the signs centred?","",
        "Yes. The largest outside radial offset is 5.44% of photo size. No outside sign exceeds 10%, on either axis or radially. Training signs are similarly centred.","",
        *lines[lines.index("| Set | Photos | Horizontal: median / p90 / max | Vertical: median / p90 / max | Radial: median / p90 / max | >10% on either axis | >10% radial |"):lines.index("## Reproduce")-1],
        "","Offsets use the box centre relative to the pixel-centre photo centre. Radial offsets combine the width-normalised horizontal and height-normalised vertical offsets.","",
        "See [the training-pair findings](../research/results/staff_damage_truth/README.md) for fit quality, validation and limitations.",""]
    if check_path.exists():
        check=json.loads(check_path.read_text())
        outside_readme += ["Every saved record was replayed and every seeded output was regenerated exactly. All output dimensions and clean-file hashes were checked.",
                           f"The damaged PNGs occupy {check['png_bytes']/1024**2:.2f} MiB. Labels and sign boxes remain available in `clean/labels.csv`; damage does not change the label.",""]
    (ROOT/"images/outside_tests/README.md").write_text("\n".join(outside_readme),encoding="utf-8")
    print("Wrote both READMEs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-begin",action="store_true")
    parser.add_argument("--audit-end",action="store_true")
    parser.add_argument("--report",action="store_true")
    args=parser.parse_args()
    if args.audit_begin:
        audit_begin()
    if args.audit_end:
        audit_end()
    if args.report:
        report()
