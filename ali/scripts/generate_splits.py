"""
dataset_split_v3.py  —  85% Train+Val (Stratified 5-Fold) / 15% Test
======================================================================
Strict Cluster/Track-Level Splitting & Audited Leakage-Free Design.

Each cluster (track) generates exactly 30 images.
All 30 images belonging to a cluster stay 100% together in one partition.

Output per split: ali/splits/split_N/
  test.csv                   ← 15% held-out (never touched during CV)
  fold_1_train.csv  }
  fold_1_val.csv    }  × 5 fold pairs
  ...               }
  fold_5_train.csv  }
  fold_5_val.csv    }
  summary.txt                ← Detailed audit + EXACT cluster IDs per class for Test and Folds
"""

import csv, random, shutil
from pathlib import Path
from collections import defaultdict

# ── Config ───────────────────────────────────────────────────────────────────
DATA_ROOT  = Path("data_set")
OUT_ROOT   = Path("ali/splits")
CLASS_DIRS = ["0", "1", "2", "3", "4"]   # label = index
N_VERSIONS = 10
K_FOLDS    = 5
FRAC_TEST  = 0.15
BASE_SEED  = 200          # version k uses seed BASE_SEED + k

# ── 1. Build track (cluster) registry ────────────────────────────────────────
registry = {}   # label → {cluster_id: [Path, ...]}
for label, cls_dir in enumerate(CLASS_DIRS):
    clusters = defaultdict(list)
    for f in sorted((DATA_ROOT / cls_dir).glob("*.png")):
        p = f.stem.split("_")
        cluster_id = f"{p[0]}_{p[1]}"
        clusters[cluster_id].append(f)
    registry[label] = dict(sorted(clusters.items()))

# Pre-compute n_test per class (fixed count; randomness is in WHICH clusters are chosen)
n_test_per_class = {
    label: max(1, round(len(clusters) * FRAC_TEST))
    for label, clusters in registry.items()
}

# ── 2. Wipe old split folders ─────────────────────────────────────────────────
for d in OUT_ROOT.glob("split_*"):
    if d.is_dir():
        shutil.rmtree(d)
print("Cleared old split folders.")

# ── 3. Generate N versions ────────────────────────────────────────────────────
FIELDS = ["filepath", "label", "track_id", "split"]

for version in range(1, N_VERSIONS + 1):
    seed = BASE_SEED + version
    rng  = random.Random(seed)
    out_dir = OUT_ROOT / f"split_{version}"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_test = []
    # test_clusters_by_class: label -> list of cluster_ids
    test_clusters_by_class = {}
    # kfold_clusters: fold_k (1..K) -> label -> list of cluster_ids assigned to VAL in fold_k
    val_clusters_by_fold = {k: defaultdict(list) for k in range(1, K_FOLDS + 1)}
    train_clusters_by_fold = {k: defaultdict(list) for k in range(1, K_FOLDS + 1)}

    for label, clusters in registry.items():
        cluster_ids = list(clusters.keys())
        rng.shuffle(cluster_ids)                    # random cluster order

        n_test = n_test_per_class[label]
        test_c_ids  = cluster_ids[:n_test]
        kfold_c_ids = cluster_ids[n_test:]         # remaining 85% for cross-validation

        test_clusters_by_class[label] = sorted(test_c_ids)

        # ── Test rows ────────────────────────────────────────────────────────
        for cid in test_c_ids:
            for fp in clusters[cid]:
                all_test.append({
                    "filepath": str(fp),
                    "label": label,
                    "track_id": cid,
                    "split": "test"
                })

        # ── Stratified fold assignment: round-robin per class ────────────────
        for i, cid in enumerate(kfold_c_ids):
            assigned_val_fold = (i % K_FOLDS) + 1  # 1-based
            val_clusters_by_fold[assigned_val_fold][label].append(cid)
            for other_fold in range(1, K_FOLDS + 1):
                if other_fold != assigned_val_fold:
                    train_clusters_by_fold[other_fold][label].append(cid)

    # ── Write test.csv ────────────────────────────────────────────────────────
    rng.shuffle(all_test)
    with open(out_dir / "test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(all_test)

    # ── Write fold_k_train.csv + fold_k_val.csv ───────────────────────────────
    fold_stats = {}   # fold -> {"train_imgs": x, "val_imgs": y}
    for k in range(1, K_FOLDS + 1):
        train_rows, val_rows = [], []
        
        # Validation rows for fold k
        for label, cids in val_clusters_by_fold[k].items():
            for cid in cids:
                for fp in registry[label][cid]:
                    val_rows.append({
                        "filepath": str(fp),
                        "label": label,
                        "track_id": cid,
                        "split": f"fold{k}_val"
                    })

        # Training rows for fold k
        for label, cids in train_clusters_by_fold[k].items():
            for cid in cids:
                for fp in registry[label][cid]:
                    train_rows.append({
                        "filepath": str(fp),
                        "label": label,
                        "track_id": cid,
                        "split": f"fold{k}_train"
                    })

        # Shuffle rows inside CSVs independently
        rng.shuffle(train_rows)
        rng.shuffle(val_rows)

        fold_stats[k] = {
            "train_imgs": len(train_rows),
            "val_imgs": len(val_rows),
            "train_clusters": sum(len(c) for c in train_clusters_by_fold[k].values()),
            "val_clusters": sum(len(c) for c in val_clusters_by_fold[k].values())
        }

        with open(out_dir / f"fold_{k}_train.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(train_rows)

        with open(out_dir / f"fold_{k}_val.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(val_rows)

    # ── Leakage Verification Checks for this version ──────────────────────────
    all_test_cids = set()
    for cids in test_clusters_by_class.values():
        all_test_cids.update(cids)

    leakage_errors = []
    for k in range(1, K_FOLDS + 1):
        k_val_cids = set()
        for cids in val_clusters_by_fold[k].values():
            k_val_cids.update(cids)
        k_train_cids = set()
        for cids in train_clusters_by_fold[k].values():
            k_train_cids.update(cids)

        # Check 1: Test vs Train
        test_train_overlap = all_test_cids.intersection(k_train_cids)
        if test_train_overlap:
            leakage_errors.append(f"Fold {k} TRAIN shares clusters with TEST: {test_train_overlap}")

        # Check 2: Test vs Val
        test_val_overlap = all_test_cids.intersection(k_val_cids)
        if test_val_overlap:
            leakage_errors.append(f"Fold {k} VAL shares clusters with TEST: {test_val_overlap}")

        # Check 3: Val vs Train in same fold
        val_train_overlap = k_val_cids.intersection(k_train_cids)
        if val_train_overlap:
            leakage_errors.append(f"Fold {k} VAL shares clusters with Fold {k} TRAIN: {val_train_overlap}")

    # ── Build Comprehensive summary.txt ───────────────────────────────────────
    total_imgs = sum(len(tracks) * 30 for tracks in registry.values())
    n_test_imgs = len(all_test)

    lines = []
    lines.append("=" * 80)
    lines.append(f"SPLIT VERSION {version} (seed={seed})  —  85% Train+Val / 15% Test")
    lines.append("CLUSTER-LEVEL PARTITIONING WITH ZERO DATA LEAKAGE")
    lines.append("=" * 80)
    lines.append("\n[1] DATASET & PARTITION OVERVIEW")
    lines.append("-" * 80)
    lines.append(f"Total Images   : {total_imgs}")
    lines.append(f"Total Clusters : {sum(len(c) for c in registry.values())} (30 images per cluster)")
    lines.append(f"Test Partition : {n_test_imgs} images ({n_test_imgs/total_imgs*100:.1f}%) | {len(all_test_cids)} clusters")
    lines.append(f"K-Fold Pool    : {total_imgs - n_test_imgs} images ({(total_imgs - n_test_imgs)/total_imgs*100:.1f}%) | {sum(len(c) for c in registry.values()) - len(all_test_cids)} clusters")
    lines.append("")
    for k in range(1, K_FOLDS + 1):
        s = fold_stats[k]
        lines.append(f"  Fold {k}: TRAIN = {s['train_imgs']:>5} imgs ({s['train_clusters']:>2} clusters)  |  "
                     f"VAL = {s['val_imgs']:>5} imgs ({s['val_clusters']:>2} clusters)  "
                     f"[Val ratio: {s['val_imgs']/(s['train_imgs']+s['val_imgs'])*100:.1f}%]")

    lines.append("\n[2] DATA LEAKAGE AUDIT VERIFICATION")
    lines.append("-" * 80)
    if not leakage_errors:
        lines.append("✓ ZERO DATA LEAKAGE DETECTED:")
        lines.append("  • No test cluster appears in any training or validation fold.")
        lines.append("  • In every fold, validation clusters are completely disjoint from training clusters.")
        lines.append("  • All 30 frames of each source cluster stay together in exactly one partition.")
    else:
        lines.append("✗ LEAKAGE WARNINGS:")
        for err in leakage_errors:
            lines.append(f"  • {err}")

    lines.append("\n[3] HELD-OUT TEST CLUSTERS PER CLASS")
    lines.append("-" * 80)
    for label in sorted(registry):
        cids = test_clusters_by_class[label]
        lines.append(f"  Class {label} ({CLASS_DIRS[label]}/) [{len(cids)} clusters, {len(cids)*30} imgs]:")
        lines.append(f"    {', '.join(cids)}")

    lines.append("\n[4] K-FOLD TRAIN & VAL CLUSTERS PER CLASS")
    lines.append("-" * 80)
    for k in range(1, K_FOLDS + 1):
        lines.append(f"\n==================== FOLD {k} ====================")
        lines.append(f"--- FOLD {k} VALIDATION (Val Clusters) ---")
        for label in sorted(registry):
            cids = sorted(val_clusters_by_fold[k][label])
            lines.append(f"  Class {label} ({CLASS_DIRS[label]}/) [{len(cids)} clusters, {len(cids)*30} imgs]:")
            lines.append(f"    {', '.join(cids) if cids else 'None'}")

        lines.append(f"\n--- FOLD {k} TRAINING (Train Clusters) ---")
        for label in sorted(registry):
            cids = sorted(train_clusters_by_fold[k][label])
            lines.append(f"  Class {label} ({CLASS_DIRS[label]}/) [{len(cids)} clusters, {len(cids)*30} imgs]:")
            lines.append(f"    {', '.join(cids) if cids else 'None'}")

    lines.append("\n" + "=" * 80)

    report = "\n".join(lines)
    with open(out_dir / "summary.txt", "w") as f:
        f.write(report + "\n")

    print(f"Generated split_{version}/ (summary.txt updated with complete cluster inventory)")

print(f"\nAll 10 splits updated successfully in {OUT_ROOT}/")
