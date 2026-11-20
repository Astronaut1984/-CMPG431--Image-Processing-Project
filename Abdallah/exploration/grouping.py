"""
grouping.py - test-time grouping: link photos that show the same physical sign, then let them vote.

Idea: GTSRB photos come in tracks (one real sign filmed ~30 times as the car approaches). If the
hidden test also holds several photos of each sign, a photo whose own answer is shaky (tiny,
covered, glared) can borrow the answer of its clearer twins. No labels are used: photos are linked
only by how alike they look (whole photo, background included, as a tiny colour thumbnail), and a
link is kept only if the two photos are each other's near neighbours and close enough.

    py -3.13 -m exploration.grouping --links --set S4      link quality on fold photos (no model)

Risk (said plainly): if two DIFFERENT signs of different classes get linked, the vote can flip a
correct answer. The link check below measures exactly that on fold photos.
"""
import argparse

import cv2
import numpy as np

from exploration import common as C


def thumb(img, size=10):
    """Whole photo (border included) -> size x size Lab thumbnail, each channel standardised."""
    lab = cv2.cvtColor(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = (lab - lab.mean((0, 1))) / (lab.std((0, 1)) + 4.0)
    return lab.ravel()


def link_features(images):
    return np.stack([thumb(im) for im in images])


def links(F, k=4, tau=None, mutual=True):
    """Return list of (i, j) links among the rows of F. tau = max distance (None = no cap)."""
    from sklearn.neighbors import NearestNeighbors
    n = len(F)
    nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(F)
    d, idx = nn.kneighbors(F)
    near = [set(idx[i, 1:][d[i, 1:] <= (np.inf if tau is None else tau)]) for i in range(n)]
    out = []
    for i in range(n):
        for j in near[i]:
            if j > i and (not mutual or i in near[j]):
                out.append((i, j))
    return out


def components(n, pairs):
    parent = np.arange(n)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def vote(labels, comp, weights=None, n_classes=5):
    """Every photo takes the (weighted) majority answer of its group; a tie keeps its own."""
    out = labels.copy()
    w = np.ones(len(labels)) if weights is None else weights
    for c in np.unique(comp):
        m = np.flatnonzero(comp == c)
        if len(m) < 2:
            continue
        tally = np.bincount(labels[m], weights=w[m], minlength=n_classes)
        best = np.flatnonzero(tally == tally.max())
        if len(best) == 1:
            out[m] = best[0]
    return out


def link_report(split_ids, k=4, taus=(None, 6.0, 5.0, 4.0)):
    images, y, groups, _ = C.photos()
    F = link_features(images)
    splits = C.split_by_id(split_ids)
    print("| k | tau | links per photo | same sign | different sign, same class | DIFFERENT CLASS | largest group | photos in a group of 2+ |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tau in taus:
        tot = same = cls = bad = 0
        big, grouped, n_all = 0, 0, 0
        for sid in split_ids:
            fop = C.fold_of_photo(splits[sid], groups)
            for f in range(1, 6):
                m = np.flatnonzero(fop == f)
                pr = links(F[m], k=k, tau=tau)
                comp = components(len(m), pr)
                for i, j in pr:
                    a, b = m[i], m[j]
                    tot += 1
                    same += groups[a] == groups[b]
                    cls += (groups[a] != groups[b]) and (y[a] == y[b])
                    bad += y[a] != y[b]
                sizes = np.bincount(comp)
                big = max(big, sizes.max())
                grouped += int(np.sum(sizes[comp] >= 2))
                n_all += len(m)
        print(f"| {k} | {tau} | {2 * tot / n_all:.2f} | {same / max(tot, 1):.4f} | {cls / max(tot, 1):.4f} | "
              f"{bad / max(tot, 1):.4f} ({bad}) | {big} | {grouped / n_all:.3f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--links", action="store_true")
    ap.add_argument("--set", default="S4")
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    ids = C.SCREEN_SETS.get(a.set, a.set.split(","))
    if a.links:
        link_report(ids, k=a.k)


if __name__ == "__main__":
    main()


# ----------------------------------------------------------------------------- grouping on full-pipeline fold answers
FAMILY = np.array([0, 0, 0, 1, 2])          # stage-1 answer -> coarse family: red round (20/30/trucks), triangle, blue


def robust_thumbs(images, s=12):
    return np.stack([cv2.cvtColor(cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3) for im in images])


def robust_dist(A, q=0.4):
    """Pairwise distance = the q-quantile of per-pixel Lab distances (ignores the most different
    60% of pixels, so a drawn occluder or glare on one photo does not separate twins)."""
    n = len(A)
    out = np.empty((n, n), np.float32)
    for i in range(0, n, 48):
        D = np.sqrt(((A[i:i + 48, None] - A[None]) ** 2).sum(-1))
        out[i:i + 48] = np.quantile(D, q, axis=2)
    np.fill_diagonal(out, np.inf)
    return out


def group_links(D, logsize, fam, k=3, max_dlog=0.35):
    n = len(D)
    nn = np.argsort(D, axis=1)[:, :k]
    near = [set(nn[i]) for i in range(n)]
    pairs = []
    for i in range(n):
        for j in near[i]:
            if j > i and i in near[j] and abs(logsize[i] - logsize[j]) < max_dlog and fam[i] == fam[j]:
                pairs.append((i, j))
    return pairs


def evaluate_grouping(s1, opinions, split_ids, keep_frames=(30, 10, 5, 3), seed=0, q=0.4, k=3):
    """Errors before/after grouping on fold photos. keep_frames: thin every sign to r random
    photos first (a test with fewer photos per sign); 30 = all."""
    from exploration import full_eval as FE
    images, y, groups, _ = C.photos()
    TH = robust_thumbs(images)
    LS = np.log([min(im.shape[:2]) for im in images])
    splits = C.split_by_id(split_ids)
    rng = np.random.default_rng(seed)
    out = {r: dict(before=0, after=0, photos=0, fixed=0, broken=0, bad_links=0, links=0) for r in keep_frames}
    for sid in split_ids:
        final, prob30 = FE.predict_split(s1, opinions, sid, return_prob=True)
        pred1, _, dec = FE.load_s1(s1, sid)
        conf = np.where(np.isnan(prob30), 1.0, np.abs(prob30 - 0.5) * 2)       # referee certainty, 1 if not routed
        fop = C.fold_of_photo(splits[sid], groups)
        for r in keep_frames:
            for f in range(1, 6):
                m = np.flatnonzero(fop == f)
                if r < 30:          # keep r random photos of every sign in the fold
                    m = np.sort(np.concatenate([rng.choice(m[groups[m] == g], min(r, int(np.sum(groups[m] == g))), replace=False)
                                                for g in np.unique(groups[m])]))
                D = robust_dist(TH[m], q)
                pairs = group_links(D, LS[m], FAMILY[pred1[m]], k=k)
                comp = components(len(m), pairs)
                new = vote(final[m], comp, weights=0.2 + conf[m])
                o = out[r]
                o["before"] += int(np.sum(final[m] != y[m]))
                o["after"] += int(np.sum(new != y[m]))
                o["fixed"] += int(np.sum((final[m] != y[m]) & (new == y[m])))
                o["broken"] += int(np.sum((final[m] == y[m]) & (new != y[m])))
                o["photos"] += len(m)
                o["links"] += len(pairs)
                o["bad_links"] += int(sum(y[m][i] != y[m][j] for i, j in pairs))
    return out


# ----------------------------------------------------------------------------- safer version: local, unsure photos only
def s1_space(images, idx, dims=60, feats=None):
    """Stage-1 features of the test photos, standardised and compressed by a PCA fitted on those
    same test photos (no labels), each axis scaled to unit spread. feats: precomputed features."""
    from sklearn.decomposition import PCA
    from pipeline.features import stage1_features
    S = feats[idx].astype(np.float32) if feats is not None else np.stack([stage1_features(images[i]) for i in idx]).astype(np.float32)
    S = (S - S.mean(0)) / (S.std(0) + 1e-3)
    Z = PCA(min(dims, len(idx) - 1), random_state=0).fit_transform(S)
    return Z / (Z.std(0) + 1e-6)


def local_vote(final, conf, Z, logsize, fam, k=5, unsure=0.8, agree=0.7, max_dlog=0.35):
    """A photo changes its answer only if it is unsure (referee certainty < `unsure`) and its k
    nearest photos (same coarse family, similar size) agree on another answer with > `agree` of
    their certainty-weighted vote. No chains: each photo looks only at its own neighbours."""
    Z = np.asarray(Z, np.float32)
    sq = (Z * Z).sum(1)
    D = sq[:, None] + sq[None] - 2 * (Z @ Z.T)          # squared distances without an n x n x d temporary
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, 1)[:, :k]
    new = final.copy()
    for i in np.flatnonzero(conf < unsure):
        j = nn[i]
        j = j[j != i]                                    # never count the photo itself (tiny batches)
        j = j[(np.abs(logsize[j] - logsize[i]) < max_dlog) & (fam[j] == fam[i])]
        if len(j) < 2:
            continue
        w = np.bincount(final[j], weights=conf[j], minlength=5)
        if w.max() > agree * w.sum() and w.argmax() != final[i]:
            new[i] = w.argmax()
    return new


def evaluate_local(s1, opinions, split_ids, keep_frames=(30, 10, 5, 3), seed=0, truck_ops=None, **kw):
    """Frozen settings (chosen on ali_01 / ali_02 before this run): k=5, unsure < 0.8, agree > 0.7."""
    from exploration import full_eval as FE
    images, y, groups, _ = C.photos()
    LS = np.log([min(im.shape[:2]) for im in images])
    splits = C.split_by_id(split_ids)
    rng = np.random.default_rng(seed)
    from pipeline.features import stage1_features
    from pipeline.training import extract
    FE1 = extract(images, stage1_features, n_jobs=8)
    out = {r: dict(before=0, after=0, photos=0, fixed=0, broken=0) for r in keep_frames}
    for sid in split_ids:
        final, prob30 = FE.predict_split(s1, opinions, sid, return_prob=True, truck_ops=truck_ops)
        pred1, _, _ = FE.load_s1(s1, sid)
        conf = np.where(np.isnan(prob30), 1.0, np.abs(prob30 - 0.5) * 2)
        fop = C.fold_of_photo(splits[sid], groups)
        for r in keep_frames:
            for f in range(1, 6):
                m = np.flatnonzero(fop == f)
                if r < 30:
                    m = np.sort(np.concatenate([rng.choice(m[groups[m] == g], min(r, int(np.sum(groups[m] == g))), replace=False)
                                                for g in np.unique(groups[m])]))
                if r == 1:
                    new = final[m]
                else:
                    Z = s1_space(images, m, feats=FE1)
                    new = local_vote(final[m], conf[m], Z, LS[m], FAMILY[pred1[m]], **kw)
                o = out[r]
                o["before"] += int(np.sum(final[m] != y[m]))
                o["after"] += int(np.sum(new != y[m]))
                o["fixed"] += int(np.sum((final[m] != y[m]) & (new == y[m])))
                o["broken"] += int(np.sum((final[m] == y[m]) & (new != y[m])))
                o["photos"] += len(m)
    return out
