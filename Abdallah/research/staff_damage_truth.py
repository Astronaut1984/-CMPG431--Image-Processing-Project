"""Paired, streaming measurements of staff edits; never reads classifier code.

Run from Abdallah: py -3.13 -m research.staff_damage_truth
Set PYTHONDONTWRITEBYTECODE=1. RGB arrays throughout this module.
"""

from __future__ import annotations

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.signal import find_peaks
from scipy import sparse
from scipy.optimize import lsq_linear

csv.field_size_limit(16*1024*1024)

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "research/results/staff_damage_truth"
TRUTH = RESULT.parent / "staff_damage_truth.csv"
ORIGINAL = ROOT / "images" / "gtsrb_original_train"
GIVEN = ROOT.parent / "Training_Set"


def read(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                       [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(path)


def json_cell(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def percentiles(values):
    values = list(values)
    return [float(v) for v in np.percentile(values, [10, 50, 90])] if values else []


def centring():
    """Roi endpoints are pixel indices; photo centre is ((W-1)/2,(H-1)/2)."""
    result = {}
    for name, path in [("outside", ROOT / "images/outside_tests/clean/labels.csv"),
                       ("training", ORIGINAL / "gtsrb_train_annotations.csv")]:
        offsets = []
        for row in csv.DictReader(path.open(encoding="utf-8-sig")):
            w, h = float(row["Width"]), float(row["Height"])
            dx = ((float(row["Roi.X1"]) + float(row["Roi.X2"])) / 2 - (w-1)/2) / w
            dy = ((float(row["Roi.Y1"]) + float(row["Roi.Y2"])) / 2 - (h-1)/2) / h
            offsets.append((abs(dx), abs(dy), float(np.hypot(dx, dy)), max(abs(dx), abs(dy))))
        offsets = np.asarray(offsets)
        stats = {"photos": len(offsets)}
        for i, key in enumerate(["abs_x", "abs_y", "euclidean", "max_axis"]):
            stats[key] = dict(zip(["median", "p90", "max"],
                                 np.percentile(offsets[:, i], [50, 90, 100]).tolist()))
        stats["over_10pct_either_axis"] = int((offsets[:, 3] > .1).sum())
        stats["over_10pct_euclidean"] = int((offsets[:, 2] > .1).sum())
        result[name] = stats
    return result


def affine_fit(x, y, mask=None, iterations=8):
    """Robust channelwise affine fit, with pixelwise outlier rejection."""
    x, y = x.reshape(-1, 3).astype(float), y.reshape(-1, 3).astype(float)
    keep = np.ones(len(x), bool) if mask is None else mask.ravel().copy()
    a, b = np.ones(3), np.zeros(3)
    for _ in range(iterations):
        if keep.sum() < 12:
            break
        for c in range(3):
            xx, yy = x[keep, c], y[keep, c]
            vx = np.var(xx)
            a[c] = np.mean((xx - xx.mean()) * (yy - yy.mean())) / max(vx, 1e-8)
            b[c] = yy.mean() - a[c] * xx.mean()
        error = np.max(np.abs(y - np.clip(x * a + b, 0, 255)), axis=1)
        centre = np.median(error[keep])
        limit = max(2., centre + 2.5 * np.median(np.abs(error[keep] - centre)))
        new = error <= limit
        if mask is not None:
            new &= mask.ravel()
        if np.array_equal(new, keep):
            break
        keep = new
    return a, b, keep


def fit_overlay(base, given, mask, white=False):
    """One scalar transmission across RGB. No observed pixels in the renderer."""
    x, y = base[mask].astype(float), given[mask].astype(float)
    if not len(x):
        return 0., [255., 255., 255.], 0.
    if white:
        z = 255 - x
        alpha = float(np.clip(np.sum(z * (y-x)) / max(np.sum(z*z), 1e-8), 0, 1))
        colour = np.full(3, 255.)
    else:
        xc, yc = x - x.mean(0), y - y.mean(0)
        transmission = float(np.clip(np.sum(xc*yc) / max(np.sum(xc*xc), 1e-8), 0, 1))
        alpha = 1 - transmission
        colour = np.clip((y.mean(0) - transmission*x.mean(0)) / max(alpha, 1e-8), 0, 255)
    prediction = x * (1-alpha) + alpha*colour
    return alpha, colour.tolist(), float(np.mean(abs(y-prediction)))


def family_evidence(original,given):
    x,y=original.astype(float),given.astype(float)
    delta=y-x
    if not np.any(delta):
        return "unchanged",{}
    changed=np.max(abs(delta),2)>1
    if .01<changed.mean()<.98:
        alpha,colour,_=fit_overlay(x,y,changed)
        poly_error=float(np.sqrt(np.mean((y[changed]-((1-alpha)*x[changed]+alpha*np.asarray(colour)))**2)))
        if alpha>.2 and np.mean(colour)<120 and poly_error<2:
            return "polygon",dict(polygon_pixel_model_rmse=poly_error)
    if (delta>2).mean()<.0001 and (delta<-2).mean()>.005:
        return "polygon",{}
    residual=(y-.85*x)/21.675
    usable=y<216
    residual=np.where(usable,residual,np.nan)
    empty=~usable.any(2)
    residual[empty]=0
    counts=np.rint(np.maximum(np.nanmedian(residual,2),0))
    counts[empty]=np.ceil(np.max((216.75-.85*x[empty])/21.675,axis=1))
    rain_prediction=np.clip(.85*x+counts[...,None]*21.675,0,217)
    rain_error=float(np.percentile(np.max(abs(y-rain_prediction),2),99))
    z=255-x
    alpha=np.clip(np.sum(z*delta,2)/np.maximum(np.sum(z*z,2),1),0,1)
    white_error=float(np.percentile(np.max(abs(y-(x*(1-alpha[...,None])+255*alpha[...,None])),2),95))
    evidence=dict(rain_pixel_model_p99=rain_error,white_pixel_model_p95=white_error)
    if rain_error<1.7 and y.max()<=217:
        return "rain",evidence
    dark_unexplained=((delta.mean(2)<-8)&(x.mean(2)<180)).mean()
    if delta.mean()>0 and dark_unexplained<.001 and white_error<16:
        return "disc",evidence
    return "unresolved",evidence


def diagnose_families():
    rows=[]
    for path in sorted(GIVEN.glob("[0-4]/*.png")):
        o,g=read(ORIGINAL/path.relative_to(GIVEN)),read(path)
        family,evidence=family_evidence(o,g)
        rows.append(dict(file_name=path.name,**{"class":int(path.parent.name)},family=family,
                         rain_pixel_model_p99=evidence.get("rain_pixel_model_p99",0),
                         white_pixel_model_p95=evidence.get("white_pixel_model_p95",0)))
    write_rows(RESULT/"family_diagnostic.csv",rows)
    from collections import Counter
    print(Counter(r["family"] for r in rows),flush=True)
    print([r for r in rows if r["family"]=="unresolved"][:20],flush=True)


def component_masks(mask, minimum=3):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= minimum:
            yield labels == i


def shape_geometry(mask):
    h, w = mask.shape
    contours = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    contour = max(contours,key=cv2.contourArea)
    simplified = cv2.approxPolyDP(contour, max(.65, .012*cv2.arcLength(contour, True)), True)
    points = simplified[:, 0].astype(float)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    area = cv2.contourArea(contour)
    ys, xs = np.nonzero(mask)
    return dict(vertices=(points / [w, h]).round(6).tolist(),
                outline=(contour[:,0].astype(float)/[w,h]).round(7).tolist(),corners=len(points),
                contours=[(c[:,0].astype(float)/[w,h]).round(7).tolist() for c in contours],
                convexity=float(area/max(hull_area, 1)), area_share=float(mask.mean()),
                centre=[float(xs.mean()/w), float(ys.mean()/h)])


def paint_objects(base, objects):
    """Render geometric descriptions only, never a pixel-difference image."""
    out = base.astype(float).copy()
    h, w = out.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    rain_layer = np.zeros((h,w),np.uint8)
    rain_step = 0.
    rain_clip = 255.
    for obj in objects:
        kind = obj["kind"]
        mask = np.zeros((h, w), np.uint8)
        if kind == "polygon":
            contours = [np.rint(np.asarray(c)*[w,h]).astype(np.int32) for c in obj.get("contours",[obj.get("outline",obj["vertices"])])]
            cv2.drawContours(mask,contours,-1,1,cv2.FILLED)
        elif kind in ("disc", "ring"):
            if "layers" in obj:
                before=out.copy()
                for layer in obj["layers"]:
                    region=np.ones((h,w),np.uint8) if layer.get("full_frame") else np.zeros((h,w),np.uint8)
                    if not layer.get("full_frame"):
                        centre=np.rint(np.asarray(layer["centre"])*[w,h]).astype(int)
                        cv2.circle(region,tuple(centre),max(0,round(layer["radius"]*min(w,h))),1,-1,cv2.LINE_8)
                    region=region.astype(bool)
                    aa=layer["alpha"]
                    out[region]=before[region]*(1-aa)+np.asarray(layer["colour"])*aa
                continue
            cx, cy = np.asarray(obj["centre"]) * [w, h]
            radius = obj["radius"] * min(w, h)
            distance = np.hypot(xx-cx, yy-cy)
            mask = ((distance <= radius) & (distance >= obj.get("inner_radius", 0)*min(w,h))).astype(np.uint8)
        elif kind == "rain":
            p1, p2 = np.rint(np.asarray(obj["ends"]) * [w, h]).astype(int)
            if obj.get("mode")=="additive_box3":
                if "contours" in obj:
                    outlines=[np.rint(np.asarray(c)*[w,h]).astype(np.int32) for c in obj["contours"]]
                    component=np.zeros((h,w),np.uint8)
                    cv2.drawContours(component,outlines,-1,1,cv2.FILLED)
                    rain_layer|=component
                else:
                    cv2.line(rain_layer,tuple(p1),tuple(p2),1,max(1,round(obj["width"]*min(w,h))),cv2.LINE_4)
                rain_step = obj["additive_step"]
                rain_clip = obj["clip_max"]
                continue
            cv2.line(mask, tuple(p1), tuple(p2), 1, max(1, round(obj["width"]*min(w,h))), cv2.LINE_8)
        else:
            raise ValueError(kind)
        alpha = obj["alpha"] * mask[..., None]
        out = out*(1-alpha) + np.asarray(obj["colour"])*alpha
    if rain_step:
        counts = cv2.boxFilter(rain_layer.astype(float),-1,(3,3),normalize=False,borderType=cv2.BORDER_REFLECT_101)
        out = np.clip(out+rain_step*counts[...,None],0,rain_clip)
    return out


def circle_geometry(mask):
    """Least-squares outer boundary circle; clipped circles carry an uncertainty flag."""
    h, w = mask.shape
    contour = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_NONE)[0], key=cv2.contourArea)
    xy = contour[:, 0].astype(float)
    interior = (xy[:, 0] > 0) & (xy[:, 0] < w-1) & (xy[:, 1] > 0) & (xy[:, 1] < h-1)
    clipped = bool(not interior.all())
    xy = xy[interior]
    if len(xy) < 6:
        return None
    design = np.column_stack((2*xy, np.ones(len(xy))))
    cx, cy, intercept = np.linalg.lstsq(design, np.sum(xy*xy, axis=1), rcond=None)[0]
    radius = np.sqrt(max(0, intercept + cx*cx + cy*cy))
    if radius < 1 or radius > 4*max(w,h):
        return None
    error = float(np.median(abs(np.hypot(xy[:,0]-cx, xy[:,1]-cy)-radius)))
    return dict(centre=[float(cx/w), float(cy/h)], radius=float((radius+.5)/min(w,h)),
                circle_boundary_error_px=error, clipped=clipped)


def line_geometry(mask):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    xy = np.column_stack((xs, ys)).astype(float)
    if len(xy) < 2:
        return None
    centre = xy.mean(0)
    vals, vecs = np.linalg.eigh((xy-centre).T @ (xy-centre)/len(xy))
    direction = vecs[:, -1]
    projection = (xy-centre) @ direction
    ends = np.array([centre+direction*projection.min(), centre+direction*projection.max()])
    length = float(np.ptp(projection)+1)
    width = max(1., len(xy)/length)
    return dict(ends=(ends/[w,h]).tolist(), centre=(centre/[w,h]).tolist(),
                length=length/min(w,h), width=width/min(w,h),
                angle=float(np.degrees(np.arctan2(direction[1], direction[0])) % 180),
                elongation=float(vals[-1]/max(vals[0], .08)), area_share=float(mask.mean()))


def detect_glare(original,given):
    """Fit visible white-disc level sets, allowing the core and halo to be offset."""
    x,y=original.astype(float),given.astype(float)
    h,w=x.shape[:2]
    z=255-x
    denom=np.sum(z*z,2)
    alpha=np.clip(np.sum(z*(y-x),2)/np.maximum(denom,1),0,1)
    valid=z.max(2)>50
    white_error=abs(y-(x*(1-alpha[...,None])+255*alpha[...,None]))
    if valid.sum()<12 or np.percentile(white_error,95)>16:
        return None
    if np.percentile(alpha[valid],90)<.008:
        return None
    histogram,edges=np.histogram(alpha[valid],bins=500,range=(0,1))
    smoothed=gaussian_filter1d(histogram.astype(float),1)
    padded=np.r_[0.,smoothed,0.]
    peaks,_=find_peaks(padded,prominence=max(.8,valid.sum()*.001),distance=4)
    peaks=peaks-1
    peaks=[i for i in peaks if 0<=i<500 and histogram[max(0,i-3):i+4].sum()>=max(6,valid.sum()*.004)]
    levels=[float((edges[i]+edges[i+1])/2) for i in peaks]
    if not levels:
        return None
    if not valid.all():
        index=distance_transform_edt(~valid,return_distances=False,return_indices=True)
        field=alpha[tuple(index)]
    else:
        field=alpha
    layers=[]
    masks=[]
    # No exposed background: the weakest observed level is an ambiguous full-photo veil.
    if levels[0]>.006 and (alpha[valid]<levels[0]*.5).mean()<.01:
        layers.append(dict(centre=[.5,.5],radius=float(.5*np.hypot(w-1,h-1)/min(w,h)),
                           full_frame=True,radius_lower_bound=True,centre_unobserved=True))
        masks.append(np.ones((h,w),bool))
    thresholds=[(a+b)/2 for a,b in zip(levels[:-1],levels[1:])]
    if levels[0]>.006 and not layers:
        thresholds.insert(0,levels[0]/2)
    for threshold in thresholds:
        target=field>threshold
        for component in component_masks(target,max(4,int(h*w*.002))):
            geometry=circle_geometry(component)
            if geometry is None:
                continue
            initial=np.asarray(geometry["centre"])*[w,h]
            nominal=geometry["radius"]*min(w,h)
            best=None
            local_valid=valid.copy()
            # Ignore other disconnected bright spots in this level set.
            local_valid &= ~target|component
            for cx in range(round(initial[0])-2,round(initial[0])+3):
                for cy in range(round(initial[1])-2,round(initial[1])+3):
                    for radius in range(max(1,round(nominal)-2),round(nominal)+3):
                        trial=np.zeros((h,w),np.uint8)
                        cv2.circle(trial,(cx,cy),radius,1,-1,cv2.LINE_8)
                        cost=int(np.sum(((trial>0)!=component)&local_valid))
                        if best is None or cost<best[0]:
                            best=(cost,cx,cy,radius,trial.astype(bool))
            cost,cx,cy,radius,mask=best
            if cost>max(8,component.sum()*.15):
                continue
            layers.append(dict(centre=[cx/w,cy/h],radius=radius/min(w,h),full_frame=False,
                               radius_lower_bound=False,boundary_mismatch_px=cost))
            masks.append(mask)
    if not layers:
        return None
    assignment=np.full((h,w),-1,int)
    for i,mask in enumerate(masks):
        assignment[mask]=i
    for i,layer in enumerate(layers):
        region=assignment==i
        if not region.any():
            layer.update(alpha=0.,colour=[255.,255.,255.])
            continue
        aa,colour,fit_mae=fit_overlay(x,y,region,white=False)
        white_fit=fit_overlay(x,y,region,white=True)
        if min(colour)<180 or white_fit[2]<fit_mae:
            aa,colour,fit_mae=white_fit
        layer.update(alpha=aa,colour=colour,fit_mae=fit_mae,visible_area_share=float(region.mean()))
    layers=[layer for layer in layers if layer["alpha"]>.002]
    if not layers:
        return None
    centres=[layer["centre"] for layer in layers if not layer["full_frame"]]
    concentric=bool(len(centres)>1 and np.max(np.ptp(np.asarray(centres)*[w,h],axis=0))<=1)
    main=next((layer for layer in layers if not layer["full_frame"]),layers[0])
    obj=dict(kind="disc",centre=main["centre"],radius=max(layer["radius"] for layer in layers),
             alpha=max(layer["alpha"] for layer in layers),colour=[255.,255.,255.],layers=layers,
             ring_count=len(layers),concentric=concentric,clipped=any(layer["full_frame"] for layer in layers),
             area_share=float((assignment>=0).mean()),
             centre_groups=len({tuple(layer["centre"]) for layer in layers if not layer["full_frame"]}))
    rmse=float(np.sqrt(np.mean((paint_objects(x,[obj])-y)**2)))
    obj["fit_rmse"]=rmse
    return obj


def global_fit(original, given):
    """Find exposed-photo affine cluster; coloured pixels distinguish overlays.

    The least changed well-supported cluster is preferred to the largest cluster:
    a disc or polygon can occupy more than half of a small photograph.
    """
    x, y = original.reshape(-1,3).astype(float), given.reshape(-1,3).astype(float)
    a, b, _ = affine_fit(original, given)
    candidates = [(np.ones(3), np.zeros(3)), (a,b)]
    chroma = x-x.mean(1,keepdims=True)
    denom = np.sum(chroma*chroma, axis=1)
    usable = denom > 100
    slopes = np.sum(chroma*(y-y.mean(1,keepdims=True)),axis=1)/np.maximum(denom,1e-9)
    shifts = y.mean(1)-slopes*x.mean(1)
    # Modes have broad colour support; quantisation spreads small-image estimates.
    hist, ae, be = np.histogram2d(slopes[usable], shifts[usable],
                                  bins=[np.linspace(0,1.6,81), np.linspace(-60,260,81)])
    for ix, iy in np.column_stack(np.unravel_index(np.argsort(hist.ravel())[-8:], hist.shape)):
        aa, bb = (ae[ix]+ae[ix+1])/2, (be[iy]+be[iy+1])/2
        mask = np.max(abs(y-np.clip(x*aa+bb,0,255)),axis=1)<7
        if mask.sum() >= max(12, .04*len(x)):
            ca, cb, _ = affine_fit(original,given,mask.reshape(original.shape[:2]))
            candidates.append((ca,cb))
    scored = []
    for ca, cb in candidates:
        error = np.max(abs(y-np.clip(x*ca+cb,0,255)),axis=1)
        support = error <= 2
        if support.mean() < .06:
            continue
        distance = np.mean(abs(ca-1)) + np.mean(abs(cb))/100
        scored.append((distance, -float(support.mean()), ca, cb, support))
    if scored:
        _, _, a, b, support = min(scored, key=lambda s:(s[0],s[1]))
    else:
        error = np.max(abs(y-np.clip(x*a+b,0,255)),axis=1)
        support = error <= 2
    return a, b, support.reshape(original.shape[:2])


def detect_objects(base, given):
    delta = given.astype(float)-base
    signed = delta.mean(2)
    dark = (signed < -3) & (np.max(abs(delta),axis=2)>4)
    bright = (signed > 3) & (np.max(abs(delta),axis=2)>4)
    objects = []
    for mask in component_masks(dark, max(3, int(dark.size*.001))):
        geometry = shape_geometry(mask)
        alpha, colour, fit_mae = fit_overlay(base,given,mask)
        if alpha > .03:
            objects.append(dict(kind="polygon", **geometry, alpha=alpha, colour=colour, fit_mae=fit_mae))
    bright_components = list(component_masks(bright, 2))
    lines = [(mask,line_geometry(mask)) for mask in bright_components]
    rain_candidates = [(mask,geo) for mask,geo in lines
                       if geo and geo["elongation"]>=2.5 and geo["area_share"]<.04]
    rain_angles = np.array([geo["angle"] for _,geo in rain_candidates])
    rain_set = set()
    if len(rain_angles)>=3:
        distance = abs((rain_angles[:,None]-rain_angles[None,:]+90)%180-90)
        seed = np.argmax((distance<15).sum(1))
        if (distance[seed]<15).sum()>=3:
            for i in np.flatnonzero(distance[seed]<15):
                mask, geo = rain_candidates[i]
                alpha, colour, fit_mae = fit_overlay(base,given,mask,white=True)
                objects.append(dict(kind="rain", **geo, alpha=alpha, colour=colour, fit_mae=fit_mae))
                rain_set.add(id(mask))
    for mask in bright_components:
        if id(mask) in rain_set or mask.sum()<max(6,bright.size*.005):
            continue
        geometry = circle_geometry(mask)
        if geometry is None:
            continue
        if geometry["circle_boundary_error_px"]>max(2.,.04*min(bright.shape)):
            continue
        alpha, colour, fit_mae = fit_overlay(base,given,mask,white=True)
        objects.append(dict(kind="disc", **geometry, alpha=alpha, colour=colour,
                            area_share=float(mask.mean()), inner_radius=0., fit_mae=fit_mae))
    return objects


@lru_cache(maxsize=48)
def box_inverse(n):
    matrix=np.eye(n)+np.eye(n,k=1)+np.eye(n,k=-1)
    matrix[0,1]=matrix[-1,-2]=2
    return np.linalg.pinv(matrix)


def detect_rain(original,given):
    """Invert the measured 3x3 box kernel, then recover thin LINE_4 segments."""
    x,y=original.astype(float),given.astype(float)
    residual=y-.85*x
    usable=y<216
    # Saturated channels contain only a lower bound on the added light.
    residual=np.where(usable,residual,np.nan)
    empty=~usable.any(2)
    residual[empty]=0
    residual=np.nanmedian(residual,axis=2)
    residual=np.nan_to_num(residual,nan=0.)
    counts=np.rint(np.maximum(residual,0)/21.675)
    h,w=counts.shape
    raw=box_inverse(h)@counts@box_inverse(w).T
    error=np.mean(abs(cv2.boxFilter((raw>.5).astype(float),-1,(3,3),normalize=False,borderType=cv2.BORDER_REFLECT_101)[~empty]-counts[~empty]))
    if error>.05:
        possible=cv2.erode(((counts>0)|empty).astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_REFLECT_101)>0
        indices=np.flatnonzero(possible)
        if 0<len(indices)<.5*counts.size:
            ay=sparse.diags([np.ones(h-1),np.ones(h),np.ones(h-1)],[-1,0,1],format="lil")
            ax=sparse.diags([np.ones(w-1),np.ones(w),np.ones(w-1)],[-1,0,1],format="lil")
            ay[0,1]=ay[-1,-2]=2
            ax[0,1]=ax[-1,-2]=2
            design=sparse.kron(ay.tocsr(),ax.tocsr(),format="csr")[:,indices]
            known=~empty.ravel()
            fit=lsq_linear(design[known],counts.ravel()[known],bounds=(0,1),
                           tol=1e-5,lsmr_tol=1e-5,max_iter=40)
            raw=np.zeros(h*w)
            raw[indices]=fit.x
            raw=raw.reshape(h,w)
    binary=(raw>.5).astype(np.uint8)
    objects=[]
    for mask in component_masks(binary,1):
        geo=line_geometry(mask)
        ys,xs=np.nonzero(mask)
        if geo is None:
            centre=[float(xs[0]/w),float(ys[0]/h)]
            geo=dict(ends=[centre,centre],centre=centre,length=1/min(w,h),width=1/min(w,h),angle=90.,elongation=1.,area_share=float(mask.mean()))
        # Ends on the observed raster, rather than projected PCA ends.
        pts=np.column_stack((xs,ys))
        axis=0 if np.ptp(xs)>np.ptp(ys) else 1
        p1,p2=pts[np.argmin(pts[:,axis])],pts[np.argmax(pts[:,axis])]
        geo["ends"]=(np.array([p1,p2])/[w,h]).tolist()
        geo["width"]=1/min(w,h)
        alpha,_,_=fit_overlay(.85*x,y,mask,white=True)
        objects.append(dict(kind="rain",**geo,alpha=alpha,colour=[255.,255.,255.],
                            contours=shape_geometry(mask)["contours"],raw_area_px=int(mask.sum()),
                            mode="additive_box3",additive_step=21.675,clip_max=217.,blur_px=3))
    if not objects:
        return None
    prediction=paint_objects(.85*x,objects)
    rmse=float(np.sqrt(np.mean((prediction-y)**2)))
    return objects,rmse


def other_edit_diagnostics(original,given,prediction,objects,a,b):
    """Test exposed background only; keep unresolved candidates separate from findings."""
    probe=np.full_like(original,128)
    covered=np.max(abs(paint_objects(probe,objects)-128),2)>1
    background=cv2.dilate(covered.astype(np.uint8),np.ones((5,5),np.uint8))==0
    result=dict(background_pixels=int(background.sum()),noise_candidate=0,blur_candidate=0,
                jpeg_candidate=0,gamma_candidate=0.,colour_shift_present=int(np.ptp(a)>.02 or np.ptp(b)>2),
                background_rmse=0.,jpeg_block_ratio=0.,other_status="no_evidence_above_tolerance")
    result["global_fitted_a"]=np.asarray(a).tolist()
    result["global_fitted_b"]=np.asarray(b).tolist()
    if background.sum()<50:
        result["other_status"]="insufficient_exposed_background"
        return result
    x,y=original.astype(float),given.astype(float)
    fa,fb,_=affine_fit(x,y,background)
    result["global_fitted_a"],result["global_fitted_b"]=fa.tolist(),fb.tolist()
    residual=y-prediction
    rms=float(np.sqrt(np.mean(residual[background]**2)))
    result["background_rmse"]=rms
    if rms<=1.5:
        return result
    yy,xx=np.indices(background.shape)
    training=background&((xx+yy)%2==0)
    testing=background&~training
    if min(training.sum(),testing.sum())<12:
        result["other_status"]="insufficient_exposed_background"
        return result
    best=rms
    for kind,parameter in [("blur",.5),("blur",1.),("blur",1.5),
                           ("gamma",.8),("gamma",.9),("gamma",1.1),("gamma",1.2)]:
        candidate=cv2.GaussianBlur(x,(0,0),parameter) if kind=="blur" else 255*(x/255)**parameter
        ca,cb,_=affine_fit(candidate,y,training)
        error=float(np.sqrt(np.mean((np.clip(candidate*ca+cb,0,255)[testing]-y[testing])**2)))
        if error<min(best*.7,best-.8):
            best=error
            result[f"{kind}_candidate"]=parameter
    gray=residual.mean(2)
    gx=abs(np.diff(gray,axis=1))
    gy=abs(np.diff(gray,axis=0))
    mx=background[:,1:]&background[:,:-1]
    my=background[1:]&background[:-1]
    bx=np.broadcast_to((np.arange(1,gray.shape[1])%8==0)[None,:],gx.shape)
    by=np.broadcast_to((np.arange(1,gray.shape[0])%8==0)[:,None],gy.shape)
    on=np.r_[gx[mx&bx],gy[my&by]]
    off=np.r_[gx[mx&~bx],gy[my&~by]]
    ratio=float(on.mean()/max(off.mean(),.1)) if len(on) and len(off) else 0.
    result["jpeg_block_ratio"]=ratio
    result["jpeg_candidate"]=int(rms>2 and ratio>2)
    result["noise_candidate"]=int(rms>2 and not result["blur_candidate"] and not result["gamma_candidate"] and not result["jpeg_candidate"])
    result["other_status"]="unresolved_background_residual" if rms>2 else "small_background_residual"
    return result


def refine_records():
    """Add exposed-background fits and honest bounds for invisible outer circles."""
    rows=load_rows()
    for i,row in enumerate(rows):
        h,w=row["height"],row["width"]
        for obj in row["objects"]:
            if obj["kind"]=="disc":
                for layer in obj.get("layers",[]):
                    if layer.get("full_frame"):
                        layer["radius"]=float(.5*np.hypot(w-1,h-1)/min(w,h))
                        layer["centre_unobserved"]=True
                obj["radius"]=max((layer["radius"] for layer in obj.get("layers",[])),default=obj["radius"])
        if row["identical"]:
            row["global_fitted_a"],row["global_fitted_b"]=[1.,1.,1.],[0.,0.,0.]
        else:
            relative=Path(str(row["class"]))/row["file_name"]
            original,given=read(ORIGINAL/relative),read(GIVEN/relative)
            prediction=np.rint(np.clip(paint_objects(np.clip(original*np.asarray(row["global_a"])+np.asarray(row["global_b"]),0,255),row["objects"]),0,255))
            row.update(other_edit_diagnostics(original,given,prediction,row["objects"],np.asarray(row["global_a"]),np.asarray(row["global_b"])))
        if (i+1)%1000==0:
            print(f"Background audit {i+1}/{len(rows)}",flush=True)
    write_rows(TRUTH,rows)
    write_rows(RESULT/"poorly_explained.csv",sorted((r for r in rows if r["poorly_explained"]),key=lambda r:-r["residual_rmse"]))
    stats=summary(rows)
    stats["centring"]=centring()
    stats["contact_sheet_files"]=contact_sheet(rows)
    (RESULT/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2),flush=True)


def remeasure_glare():
    rows=load_rows()
    count=0
    for row in rows:
        if row["family"]!="disc":
            continue
        relative=Path(str(row["class"]))/row["file_name"]
        result,_=measure(read(ORIGINAL/relative),read(GIVEN/relative))
        row.update(result)
        row["combination"]="+".join((["global"] if row["global_present"] else [])+row["kinds"])
        count+=1
        if count%250==0:
            print(f"Glare refinement {count}/1872",flush=True)
    # All records get the same columns, including background affine estimates.
    for row in rows:
        row.setdefault("global_fitted_a",row["global_a"])
        row.setdefault("global_fitted_b",row["global_b"])
    write_rows(TRUTH,rows)
    refine_records()


def measure(original, given):
    if original.shape != given.shape:
        raise ValueError("Pair dimensions differ")
    h,w = original.shape[:2]
    identical = np.array_equal(original,given)
    if identical:
        a,b,support = np.ones(3),np.zeros(3),np.ones((h,w),bool)
        objects = []
    else:
        family,evidence=family_evidence(original,given)
        glare = detect_glare(original,given) if family=="disc" else None
        if glare is not None:
            a,b = np.ones(3),np.zeros(3)
            support = np.max(abs(given.astype(float)-original),axis=2)<=2
            objects = [glare]
        elif family=="disc":
            a,b=np.ones(3),np.zeros(3)
            support=np.max(abs(given.astype(float)-original),2)<=2
            alpha,colour,fit_mae=fit_overlay(original,given,np.ones((h,w),bool),white=True)
            bound=float(.5*np.hypot(w-1,h-1)/min(w,h))
            layer=dict(centre=[.5,.5],radius=bound,full_frame=True,radius_lower_bound=True,
                       centre_unobserved=True,alpha=alpha,colour=colour)
            objects=[dict(kind="disc",centre=[.5,.5],radius=bound,alpha=alpha,colour=colour,
                          layers=[layer],ring_count=1,concentric=False,clipped=True,area_share=1.,
                          geometry_unresolved=True,fit_mae=fit_mae)]
        elif family=="polygon":
            a,b=np.ones(3),np.zeros(3)
            support=np.max(abs(given.astype(float)-original),2)<=2
            changed=np.max(abs(given.astype(float)-original),2)>1
            alpha,colour,fit_mae=fit_overlay(original,given,changed)
            objects=[dict(kind="polygon",**shape_geometry(mask),alpha=alpha,colour=colour,fit_mae=fit_mae)
                     for mask in component_masks(changed,1)]
        elif family=="rain":
            a,b=np.full(3,.85),np.zeros(3)
            support=np.max(abs(given.astype(float)-.85*original),2)<=2
            rain=detect_rain(original,given)
            objects=rain[0] if rain is not None else []
        else:
            a,b,support = global_fit(original,given)
            rain=detect_rain(original,given) if np.max(abs(a-.85))<.025 and np.max(abs(b))<3 else None
            if rain is not None:
                a,b=np.full(3,.85),np.zeros(3)
                objects=rain[0]
            else:
                objects = detect_objects(np.clip(original*a+b,0,255),given)
    base = np.clip(original*a+b,0,255)
    prediction = np.rint(np.clip(paint_objects(base,objects),0,255))
    residual = given.astype(float)-prediction
    per_pixel = np.max(abs(residual),axis=2)
    raw = given.astype(float)-original
    change = np.max(abs(base-original),axis=2)
    kinds = sorted({obj["kind"] for obj in objects})
    global_present = bool(np.percentile(change,90)>2)
    rms = float(np.sqrt(np.mean(residual**2)))
    raw_energy = float(np.mean(raw**2))
    gray_residual = residual.mean(2).astype(np.float32)
    gray = original.mean(2).astype(np.float32)
    lap = cv2.Laplacian(gray,cv2.CV_32F)
    correlation = float(np.sum(gray_residual*lap)/np.sqrt(max(np.sum(gray_residual**2)*np.sum(lap**2),1e-9)))
    diagnostics=other_edit_diagnostics(original,given,prediction,objects,a,b)
    rain_angles=np.array([obj["angle"] for obj in objects if obj["kind"]=="rain" and obj["elongation"]>3])
    if len(rain_angles):
        mean_angle=np.degrees(np.angle(np.mean(np.exp(2j*np.radians(rain_angles)))))/2%180
        spread=float(np.percentile(abs((rain_angles-mean_angle+90)%180-90),90))
    else:
        mean_angle,spread=0.,0.
    return dict(width=w,height=h,identical=int(identical),global_present=int(global_present),
                family="unchanged" if identical else family,
                global_a=a.tolist(),global_b=b.tolist(),global_gamma=1.,
                exposed_share=float(support.mean()),global_ambiguous=int(support.mean()<.1),
                kinds=kinds,objects=objects,polygon_count=sum(o["kind"]=="polygon" for o in objects),
                glare_count=sum(o["kind"] in ("disc","ring") for o in objects),
                rain_count=sum(o["kind"]=="rain" for o in objects),
                rain_angle=float(mean_angle),rain_angle_p90_deviation=spread,
                rain_parallel=int(len(rain_angles)>0 and spread<15),
                residual_mae=float(abs(residual).mean()),residual_rmse=rms,
                residual_p90=float(np.percentile(per_pixel,90)),residual_max=float(per_pixel.max()),
                residual_gt3_share=float((per_pixel>3).mean()),
                explained_energy=1-float(np.mean(residual**2))/max(raw_energy,1e-9),
                residual_laplacian_correlation=correlation,
                poorly_explained=int(rms>3 or (per_pixel>5).mean()>.02),**diagnostics), prediction


def scout():
    """Small paired-image diagnostic; writes only new task outputs."""
    RESULT.mkdir(parents=True, exist_ok=True)
    old = list(csv.DictReader((RESULT.parent / "ta_vs_original.csv").open()))
    choices = []
    for kind in sorted({r["kind"] for r in old}):
        group = [r for r in old if r["kind"] == kind]
        choices += group[:2] + group[len(group)//2:len(group)//2+1]
    tile, line = 170, 210
    canvas = Image.new("RGB", (tile * 4, line * len(choices)), "white")
    draw = ImageDraw.Draw(canvas)
    info = []
    for i, row in enumerate(choices):
        rel = Path(row["class"]) / row["file_name"]
        o, g = read(ORIGINAL / rel), read(GIVEN / rel)
        a, b, keep = affine_fit(o, g)
        fit = np.clip(o * a + b, 0, 255)
        error = np.max(abs(g - fit), axis=2)
        raw = g.astype(float) - o
        exact = np.max(abs(raw), axis=2) <= 1
        hist = np.percentile(error, [10, 50, 90, 99]).round(2).tolist()
        info.append(dict(file=str(rel), old_kind=row["kind"], a=a.tolist(), b=b.tolist(),
                         exact=float(exact.mean()), fit_error=hist))
        images = [g, o, np.clip(raw * 2 + 128, 0, 255).astype(np.uint8),
                  np.clip(abs(g-fit)*4, 0, 255).astype(np.uint8)]
        for j, im in enumerate(images):
            canvas.paste(Image.fromarray(im).resize((tile, tile)), (j*tile, i*line+38))
        draw.text((3, i*line), f"{rel} {row['kind']}", fill="black")
        draw.text((3, i*line+17), f"a={a.round(2)} b={b.round(1)} residual={hist}", fill="black")
    canvas.save(RESULT / "scout.png")
    (RESULT / "scout.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=1))


def inspect_samples():
    names = ["0/00000_00000_00000.png","0/00000_00000_00002.png",
             "0/00000_00000_00012.png","0/00000_00000_00015.png",
             "0/00000_00005_00013.png","1/00001_00073_00019.png",
             "1/00001_00003_00019.png","2/00010_00038_00020.png"]
    canvas = Image.new("RGB",(200*5,240*len(names)),"white")
    draw = ImageDraw.Draw(canvas)
    for i,name in enumerate(names):
        o,g = read(ORIGINAL/name),read(GIVEN/name)
        m,pred = measure(o,g)
        alpha = np.sum((255-o.astype(float))*(g.astype(float)-o),axis=2)/np.maximum(np.sum((255-o.astype(float))**2,axis=2),1)
        scalar = .85*o
        residual = g.astype(float)-scalar
        print(name,json_cell({k:v for k,v in m.items() if k!="objects"}),flush=True)
        print("objects",json_cell(m["objects"]),flush=True)
        print("alpha",np.percentile(alpha,[0,10,50,90,100]).round(3),".85 residual modes",
              sorted(zip(*np.unique(np.rint(residual.mean(2)).astype(int),return_counts=True)),key=lambda x:-x[1])[:15],flush=True)
        images = [g,o,np.repeat(np.clip(alpha*255,0,255).astype(np.uint8)[...,None],3,axis=2),
                  np.clip(residual+128,0,255).astype(np.uint8),pred.astype(np.uint8)]
        for j,im in enumerate(images):
            canvas.paste(Image.fromarray(im).resize((200,200)),(j*200,i*240+35))
        draw.text((3,i*240+5),name+f" RMSE {m['residual_rmse']:.2f}",fill="black")
    canvas.save(RESULT/"inspect.png")


def write_rows(path, rows):
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer = None
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream,fieldnames=list(row))
                writer.writeheader()
            writer.writerow({key:json_cell(value) if isinstance(value,(list,dict)) else value
                             for key,value in row.items()})


def load_rows(path=TRUTH):
    rows = []
    for row in csv.DictReader(path.open(encoding="utf-8")):
        for key,value in list(row.items()):
            if key in ("file_name","combination"):
                continue
            try:
                row[key] = json.loads(value)
            except (ValueError,TypeError):
                pass
        rows.append(row)
    return rows


def summary(rows):
    groups = {}
    for row in rows:
        group = row["combination"]
        groups[group] = groups.get(group,0)+1
    stats = dict(photos=len(rows),identical=sum(r["identical"] for r in rows),
                 global_photos=sum(r["global_present"] for r in rows),combinations=groups,
                 poorly_explained=sum(r["poorly_explained"] for r in rows),
                 residual_rmse=percentiles(r["residual_rmse"] for r in rows),
                 residual_mae=percentiles(r["residual_mae"] for r in rows),
                 explained_energy=percentiles(r["explained_energy"] for r in rows if not r["identical"]))
    stats["object_photos"] = {kind:sum(any(o["kind"]==kind for o in r["objects"]) for r in rows)
                               for kind in ("polygon","disc","ring","rain")}
    return stats


def contact_sheet(rows):
    selected = []
    for kind in ("polygon","disc","ring","rain"):
        group = [r for r in rows if kind in r["kinds"]]
        group.sort(key=lambda r:r["residual_rmse"])
        if group:
            selected.extend(group[i] for i in sorted(set([len(group)//4,len(group)//2,3*len(group)//4])))
    global_only = [r for r in rows if r["global_present"] and not r["objects"]]
    selected.extend(global_only[:2])
    selected.extend(sorted(rows,key=lambda r:r["residual_rmse"],reverse=True)[:5])
    tile, line = 156, 190
    canvas = Image.new("RGB",(tile*3,line*len(selected)+25),"white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4,3),"Given                         Original                      Detected objects",fill="black")
    for i,row in enumerate(selected):
        rel = Path(str(row["class"]))/row["file_name"]
        g,o = read(GIVEN/rel),read(ORIGINAL/rel)
        flat = np.full_like(o,100)
        overlay = np.clip(paint_objects(flat,row["objects"]),0,255).astype(np.uint8)
        for j,im in enumerate((g,o,overlay)):
            canvas.paste(Image.fromarray(im).resize((tile,tile),Image.Resampling.NEAREST),(j*tile,i*line+50))
        draw.text((3,i*line+27),f"{rel} {row['combination']} RMSE={row['residual_rmse']:.2f}",fill="black")
    canvas.save(RESULT/"contact_sheet.png")
    return [f"{r['class']}/{r['file_name']}" for r in selected]


def main():
    RESULT.mkdir(parents=True,exist_ok=True)
    paths = sorted(GIVEN.glob("[0-4]/*.png"))
    rows = []
    for i,path in enumerate(paths):
        relative = path.relative_to(GIVEN)
        original,given = read(ORIGINAL/relative),read(path)
        result,_ = measure(original,given)
        frame = int(path.stem.split("_")[-1])
        result = dict(file_name=path.name,**{"class":int(path.parent.name)},frame=frame,**result)
        result["combination"] = "+".join((["global"] if result["global_present"] else [])+result["kinds"]) or ("unchanged" if result["identical"] else "unresolved")
        rows.append(result)
        if (i+1)%500==0:
            print(f"Measured {i+1}/{len(paths)}",flush=True)
    assert len(rows)==6960 and sum(r["identical"] for r in rows)==1390
    write_rows(TRUTH,rows)
    write_rows(RESULT/"poorly_explained.csv",sorted((r for r in rows if r["poorly_explained"]),key=lambda r:-r["residual_rmse"]))
    stats = summary(rows)
    stats["centring"] = centring()
    stats["contact_sheet_files"] = contact_sheet(rows)
    (RESULT/"summary.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
    print(json.dumps(stats,indent=2),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scout", action="store_true")
    parser.add_argument("--inspect",action="store_true")
    parser.add_argument("--families",action="store_true")
    parser.add_argument("--refine-records",action="store_true")
    parser.add_argument("--remeasure-glare",action="store_true")
    args = parser.parse_args()
    if args.scout:
        scout()
    elif args.inspect:
        inspect_samples()
    elif args.families:
        diagnose_families()
    elif args.refine_records:
        refine_records()
    elif args.remeasure_glare:
        remeasure_glare()
    else:
        main()
