"""Classical stage-1 redesigns for the grouped exploration screen."""

import itertools
import threading
from functools import partial

import cv2
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from sklearn.cluster import MiniBatchKMeans
from sklearn.kernel_approximation import Nystroem
from sklearn.svm import LinearSVC, SVC

from exploration import common as C
from pipeline import features as F
from pipeline.images import prepare_sign, redness


SIZE = 48
YY, XX = np.indices((SIZE, SIZE))
COLOR_HOG = F._hog((SIZE, SIZE), cell=8, bins=12, signed=True)
PATCH_HOG = F._hog((24, 24), cell=6, bins=9, signed=True)
SIFT_POINTS = tuple(cv2.KeyPoint(x, y, 12, 0) for y in range(8, 41, 8) for x in range(8, 41, 8))
SIFT_LOCAL = threading.local()
SIFT_QUADRANTS = (YY[:5, :5] >= 2) * 2 + (XX[:5, :5] >= 2)
SIFT_REGIONS = (np.arange(25), *(np.flatnonzero(SIFT_QUADRANTS == i) for i in range(4)))
SIFT_PROJECTION = np.linalg.qr(np.random.default_rng(0).standard_normal((128, 32)))[0].astype(np.float32)


def gray_and_red(img, crop):
    sign = prepare_sign(img, SIZE, crop)
    return cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)), redness(sign)


def grid_ids(grid):
    return (YY * grid // SIZE) * grid + XX * grid // SIZE


def normalize_blocks(blocks):
    return blocks / np.maximum(np.linalg.norm(blocks, axis=-1, keepdims=True), 1e-6)


def gradients(channel, bins):
    dx = cv2.Sobel(channel, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(channel, cv2.CV_32F, 0, 1, ksize=1)
    mag, angle = cv2.cartToPolar(dx, dy)
    return mag, angle * (bins / (2 * np.pi))


def oriented_hist(mag, angle, cells, n_cells, bins):
    lo = angle.astype(np.int32)
    frac = angle - lo
    a = np.bincount((cells * bins + lo % bins).ravel(), (mag * (1 - frac)).ravel(),
                    minlength=n_cells * bins)
    b = np.bincount((cells * bins + (lo + 1) % bins).ravel(), (mag * frac).ravel(),
                    minlength=n_cells * bins)
    return (a + b).reshape(n_cells, bins).astype(np.float32)


PYRAMID = {g: grid_ids(g) for g in (1, 2, 4, 6)}


def phog(img, crop=0.15):
    blocks = []
    for ch in gray_and_red(img, crop):
        mag, angle = gradients(ch, 12)
        for g, cells in PYRAMID.items():
            h = oriented_hist(mag, angle, cells, g * g, 12)
            blocks.append((h / max(h.sum(), 1) / 8).ravel())
    return np.concatenate(blocks)


def color_hog(img, crop=0.15):
    sign = prepare_sign(img, SIZE, crop)
    # OpenCV's three-channel HOG uses the largest channel gradient at each pixel.
    return np.concatenate([COLOR_HOG.compute(sign), COLOR_HOG.compute(redness(sign)),
                           F.lbp_histograms(cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY)))])


def ring_aligned(img, crop=0.15):
    view = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    mask = (redness(view) > 62).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return F.stage1_features(img, crop)
    rim = max(contours, key=cv2.contourArea)
    if len(rim) < 32 or cv2.contourArea(rim) < 500:
        return F.stage1_features(img, crop)
    center, axes, angle = cv2.fitEllipse(rim)
    if min(axes) < 36 or max(axes) > 66 or min(axes) / max(axes) < 0.70:
        return F.stage1_features(img, crop)
    offset = np.asarray(center) - 31.5
    if np.max(np.abs(offset)) > 8:
        return F.stage1_features(img, crop)
    theta = np.deg2rad(angle)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    # Dampen changes toward a circle of diameter 52, preserving the upright orientation.
    transform = (np.eye(2) + rotation @ np.diag(52 / np.asarray(axes)) @ rotation.T) / 2
    shift = 31.5 - transform @ (31.5 + offset / 2)
    aligned = cv2.warpAffine(view, np.column_stack((transform, shift)), (64, 64),
                             borderMode=cv2.BORDER_REPLICATE)
    return F.stage1_features(aligned, crop)


CO_CELLS = grid_ids(3)


def cohog(img, crop=0.15):
    gray, red = gray_and_red(img, crop)
    mag, angle = gradients(gray, 8)
    code = np.rint(angle).astype(np.int32) % 8
    blocks = []
    for dy, dx in ((0, 2), (2, 0), (2, 2), (2, -2)):
        start = np.s_[:SIZE - dy, max(0, -dx):min(SIZE, SIZE - dx)]
        end = np.s_[dy:, max(dx, 0):min(SIZE, SIZE + dx)]
        ids = CO_CELLS[start] * 64 + code[start] * 8 + code[end]
        h = np.bincount(ids.ravel(), np.minimum(mag[start], mag[end]).ravel(), minlength=9 * 64)
        blocks.append(np.sqrt(h / max(h.sum(), 1)).astype(np.float32))
    mag, angle = gradients(red, 12)
    h = oriented_hist(mag, angle, PYRAMID[6], 36, 12)
    blocks.append(np.sqrt(h / max(h.sum(), 1)).ravel())
    return np.concatenate(blocks)


def polar_cells():
    x, y = XX - 23.5, YY - 23.5
    radius = np.hypot(x, y)
    band = np.digitize(radius, (8, 16, 24))
    sector = np.floor((np.arctan2(y, x) + np.pi) * (12 / (2 * np.pi))).astype(int) % 12
    return (band * 12 + sector).astype(np.int32)


POLAR_CELLS = polar_cells()


def radial(img, crop=0.15):
    blocks = []
    for ch in gray_and_red(img, crop):
        mag, angle = gradients(ch, 12)
        h = oriented_hist(mag, angle, POLAR_CELLS, 48, 12)
        blocks.append(np.sqrt(h / max(h.sum(), 1)).ravel())
    return np.concatenate(blocks)


def local_dct(img, crop=0.15):
    gray, red = gray_and_red(img, crop)
    blocks = []
    for ch in (gray, red):
        for y in range(0, 25, 8):
            for x in range(0, 25, 8):
                tile = ch[y:y + 24, x:x + 24].astype(np.float32)
                coefs = cv2.dct(tile)[:6, :6].copy()
                mean = coefs[0, 0] / (24 * 255)
                coefs[0, 0] = 0
                blocks.append(np.r_[mean, normalize_blocks(coefs.ravel())])
    return np.concatenate(blocks)


def color_grid(sign, grid):
    b, g, r = np.moveaxis(sign.astype(np.float32), -1, 0)
    total = r + g + b + 24
    maps = ((r - np.maximum(g, b)) / total, (b - np.maximum(r, g)) / total,
            (np.minimum(r, g) - b) / total, total / 789)
    return np.concatenate([cv2.resize(m, (grid, grid), interpolation=cv2.INTER_AREA).ravel() for m in maps])


def dense_sift(img, crop=0.15):
    sign = prepare_sign(img, SIZE, crop)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    if not hasattr(SIFT_LOCAL, "descriptor"):
        SIFT_LOCAL.descriptor = cv2.SIFT_create()
    _, desc = SIFT_LOCAL.descriptor.compute(gray, SIFT_POINTS)
    root = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))
    return np.concatenate([(root @ SIFT_PROJECTION).ravel(), color_grid(sign, 6)])


def vlad_features(codebook, X, rows):
    centers = codebook.cluster_centers_
    n_local = 25 * centers.shape[1]
    out = np.empty((len(rows), len(SIFT_REGIONS) * centers.size + X.shape[1] - n_local), np.float16)
    for start in range(0, len(rows), 128):
        a = X[rows[start:start + 128]].astype(np.float32)
        patch = a[:, :n_local].reshape(len(a), 25, -1)
        ids = codebook.predict(patch.reshape(len(a) * 25, -1)).reshape(len(a), 25)
        residual = patch - centers[ids]
        groups = np.arange(len(a))[:, None]
        parts = []
        for region in SIFT_REGIONS:
            bank = np.zeros((len(a), *centers.shape), np.float32)
            np.add.at(bank, (groups, ids[:, region]), residual[:, region])
            signed_root = np.sign(bank) * np.sqrt(np.abs(bank))
            parts.append(normalize_blocks(signed_root.reshape(len(a), -1)))
        out[start:start + len(a)] = np.hstack([*parts, a[:, n_local:]])
    return out


def vlad_fit(X, rows, labels, ctx):
    orig = rows[ctx["kind"][rows] == "orig"]
    rng = np.random.default_rng(0)
    sample = rng.choice(orig, min(len(orig), 700), replace=False)
    patch = X[sample, :800].astype(np.float32).reshape(-1, 32)
    codebook = MiniBatchKMeans(n_clusters=8, batch_size=512, n_init=3, random_state=0).fit(patch)
    z = vlad_features(codebook, X, rows)
    return codebook, C.LeanSVM(k=128, cache_size=48).fit(z, np.arange(len(z)), labels)


def vlad_predict(model, X, rows):
    codebook, svm = model
    z = vlad_features(codebook, X, rows)
    return svm_predict(svm, z, np.arange(len(z)))


def chi2_fit(X, rows, labels, ctx):
    basis = Nystroem(kernel="chi2", gamma=2.0, n_components=256, random_state=0)
    originals = rows[ctx["kind"][rows] == "orig"]
    basis.fit(X[originals].astype(np.float32))
    z = chi2_features(basis, X, rows)
    return basis, LinearSVC(C=10, class_weight="balanced", dual=False, max_iter=2000).fit(z, labels)


def chi2_features(basis, X, rows):
    z = np.empty((len(rows), len(basis.components_)), np.float32)
    for start in range(0, len(rows), 256):
        batch = X[rows[start:start + 256]].astype(np.float32)
        z[start:start + len(batch)] = basis.transform(batch)
    return z


def chi2_predict(model, X, rows):
    basis, svc = model
    margins = svc.decision_function(chi2_features(basis, X, rows))
    return svc.classes_[margins.argmax(axis=1)], margins[:, 1] - margins[:, 0]


def family_features(img, crop=0.15):
    sign = prepare_sign(img, SIZE, max(0.0, crop - 0.08))
    return np.concatenate([color_grid(sign, 8), color_hog(img, crop)])


def family_fit(X, rows, labels, ctx):
    coarse = np.maximum(labels - 2, 0)
    family = C.LeanSVM(k=48, cache_size=32).fit(X[:, :256], rows, coarse)
    is_red = labels < 3
    red_expert = C.LeanSVM(k=144, cache_size=48).fit(X[:, 256:], rows[is_red], labels[is_red])
    return family, red_expert


def family_predict(model, X, rows):
    family, red_expert = model
    coarse = family.predict(X[:, :256], rows)
    red, pair = svm_predict(red_expert, X[:, 256:], rows)
    return np.where(coarse == 0, red, coarse + 2), pair


def whiten_fit(X, rows, labels, ctx):
    pca = C.LeanPCA(144).fit(X, rows)
    z = pca.transform(X, rows)
    within = np.zeros((z.shape[1], z.shape[1]), np.float32)
    for label in np.unique(labels):
        x = z[labels == label]
        x -= x.mean(axis=0)
        within += x.T @ x
    within /= len(z)
    # Regularized pooled within-class whitening retains variation orthogonal to class means.
    eig, vectors = eigh(within, check_finite=False)
    transform = (vectors / np.sqrt(np.maximum(eig, 0) + eig.mean())) @ vectors.T
    svc = SVC(C=10, class_weight="balanced", cache_size=48).fit(z @ transform, labels)
    return pca, transform, svc


def whiten_predict(model, X, rows):
    pca, transform, svc = model
    z = pca.transform(X, rows) @ transform
    return svc.predict(z), -C.pair_score_ovo(svc, z)


def resolution_features(img, crop=0.15):
    return np.r_[F.stage1_features(img, crop), np.float32(min(img.shape[:2]))]


def low_resolution_weight(sizes):
    return np.clip((56 - sizes.astype(np.float32)) / 20, 0, 1)


def resolution_fit(X, rows, labels, ctx):
    pca = C.LeanPCA(192).fit(X[:, :-1], rows)
    z = pca.transform(X[:, :-1], rows)
    weights = 0.15 + 0.85 * low_resolution_weight(X[rows, -1])
    global_svm = SVC(C=10, class_weight="balanced", cache_size=48, decision_function_shape="ovo").fit(z, labels)
    small_svm = SVC(C=10, class_weight="balanced", cache_size=48, decision_function_shape="ovo")
    small_svm.fit(z, labels, sample_weight=weights / weights.mean())
    return pca, global_svm, small_svm


def resolution_predict(model, X, rows):
    pca, global_svm, small_svm = model
    z = pca.transform(X[:, :-1], rows)
    margins = global_svm.decision_function(z)
    weight = 0.75 * low_resolution_weight(X[rows, -1])
    low = weight > 0
    if low.any():
        small_margins = small_svm.decision_function(z[low])
        margins[low] += weight[low, None] * (small_margins - margins[low])
    classes = global_svm.classes_
    votes = np.zeros((len(z), len(classes)), dtype=np.int8)
    for i, (a, b) in enumerate(itertools.combinations(range(len(classes)), 2)):
        leans_a = margins[:, i] > 0
        votes[:, a] += leans_a
        votes[:, b] += ~leans_a
    return classes[votes.argmax(axis=1)], -margins[:, 0]


def prototype_fit(X, rows, labels, ctx):
    pca = C.LeanPCA(96).fit(X, rows)
    z = pca.transform(X, rows)
    original = ctx["kind"][rows] == "orig"
    groups = ctx["group"][rows]
    tracks = []
    classes = []
    for group in np.unique(groups[original]):
        members = np.flatnonzero((groups == group) & original)
        tracks.append([block.mean(axis=0) for block in np.array_split(z[members], 3)])
        classes.append(labels[members[0]])
    return pca, np.asarray(tracks), np.asarray(classes)


def prototype_predict(model, X, rows):
    pca, tracks, classes = model
    z = pca.transform(X, rows)
    costs = np.empty((len(z), 5), np.float32)
    for start in range(0, len(z), 256):
        batch = z[start:start + 256]
        distance = cdist(batch, tracks.reshape(-1, tracks.shape[-1]), metric="sqeuclidean")
        by_track = distance.reshape(len(batch), len(tracks), 3).min(axis=2)
        for label in range(5):
            local = by_track[:, classes == label]
            costs[start:start + len(batch), label] = np.partition(local, 1, axis=1)[:, :2].mean(axis=1)
    log_costs = np.log1p(costs)
    return costs.argmin(axis=1), log_costs[:, 0] - log_costs[:, 1]


PATCH_REGIONS = ((0, 0), (0, 16), (16, 0), (16, 16), (8, 8))
PATCH_DIM = 2 * PATCH_HOG.getDescriptorSize()


def patch_features(img, crop=0.15):
    gray, red = gray_and_red(img, crop)
    return np.concatenate([PATCH_HOG.compute(cv2.resize(ch[y:y + 32, x:x + 32], (24, 24)))
                           for y, x in PATCH_REGIONS for ch in (gray, red)])


def patch_columns(X, index):
    return X[:, index * PATCH_DIM:(index + 1) * PATCH_DIM]


def patch_fit(X, rows, labels, ctx):
    return [C.LeanSVM(k=64, cache_size=32).fit(patch_columns(X, i), rows, labels)
            for i in range(len(PATCH_REGIONS))]


def patch_predict(models, X, rows):
    margins = np.stack([m.decision_function(patch_columns(X, i), rows) for i, m in enumerate(models)])
    # Drop the highest and lowest margin per class and average the remaining views.
    pooled = np.sort(margins, axis=0)[1:-1].mean(axis=0)
    # The discriminating digit appears in the left views and center.
    pair = np.median(margins[[0, 2, 4], :, 1] - margins[[0, 2, 4], :, 0], axis=0)
    return pooled.argmax(axis=1), pair


def line_kernels():
    kernels = []
    for length in (5, 9):
        radius = length // 2
        for angle in np.arange(8) * (np.pi / 8):
            step = np.rint(radius * np.array([np.cos(angle), np.sin(angle)])).astype(int)
            kernel = np.zeros((length, length), np.uint8)
            cv2.line(kernel, tuple(radius - step), tuple(radius + step), 1)
            kernels.append(kernel)
    return tuple(kernels)


LINES = line_kernels()


def morphology(img, crop=0.15):
    sign = prepare_sign(img, SIZE, crop)
    gray = cv2.equalizeHist(cv2.cvtColor(sign, cv2.COLOR_BGR2GRAY))
    pooled = []
    for channel, operator in ((gray, cv2.MORPH_BLACKHAT), (redness(sign), cv2.MORPH_TOPHAT)):
        for kernel in LINES:
            response = cv2.morphologyEx(channel, operator, kernel).astype(np.float32) / 255
            pooled.append(cv2.resize(response, (6, 6), interpolation=cv2.INTER_AREA).ravel())
    return np.concatenate([*pooled, color_grid(sign, 6)])


def svm_fit(X, rows, labels, ctx, *, k=144):
    return C.LeanSVM(k=k, cache_size=48).fit(X, rows, labels)


def svm_predict(model, X, rows):
    z = model.pca.transform(X, rows)
    return model.svc.predict(z), -C.pair_score_ovo(model.svc, z)


def variant(name, feature, about, fit=svm_fit, predict=svm_predict):
    return dict(name=name, feature=feature, fit=fit, predict=predict, about=about)


S1VARIANTS = {v["name"]: v for v in (
    variant("codex_phog", phog, "Signed gradient pyramids on grayscale and redness"),
    variant("codex_colorhog", color_hog, "Max-channel BGR HOG plus red HOG and LBP"),
    variant("codex_family", family_features, "Color/layout family router with a three-class red-sign SVM",
            family_fit, family_predict),
    variant("codex_ring", ring_aligned, "Guarded affine red-ring normalization before baseline features",
            partial(svm_fit, k=192)),
    variant("codex_cohog", cohog, "Local gradient co-occurrences plus redness histograms"),
    variant("codex_radial", radial, "Signed gradient histograms pooled in polar sectors"),
    variant("codex_dct", local_dct, "Overlapping local luminance and redness DCT descriptors"),
    variant("codex_vlad", dense_sift, "Fold-local spatial VLAD of dense RootSIFT with color layout",
            vlad_fit, vlad_predict),
    variant("codex_chi2", phog, "Nystroem chi-square kernel and linear SVM on PHOG", chi2_fit, chi2_predict),
    variant("codex_whiten", color_hog, "Regularized within-class whitening before RBF SVM",
            whiten_fit, whiten_predict),
    variant("codex_prototype", color_hog, "Nearest-track prototypes pooled separately per class",
            prototype_fit, prototype_predict),
    variant("codex_patches", patch_features, "Trimmed vote across five overlapping local SVMs",
            patch_fit, patch_predict),
    variant("codex_morph", morphology, "Pooled multiscale directional black-hat and top-hat responses"),
    variant("codex_resolution", resolution_features, "Size-gated blend of global and small-image-weighted SVMs",
            resolution_fit, resolution_predict),
)}
