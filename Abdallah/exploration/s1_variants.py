"""
s1_variants.py - my stage-1 variants for s1_screen.py (Codex's are in codex_s1.py).

ring: Codex's guarded red-ring alignment (codex_s1.ring_aligned: when the red rim fits a plausible
      ellipse near the centre, the photo is moved/scaled half-way toward a centred circle) followed
      by TODAY's stage-1 features and TODAY's model (PCA 192, C=10). Codex's own 'codex_ring' used
      PCA 144, which mixes two changes; this isolates the alignment.
"""
from exploration.codex_s1 import ring_aligned
from exploration.s1_screen import svm5_fit, svm5_predict

S1VARIANTS = {
    "ring": dict(name="ring", feature=ring_aligned, fit=svm5_fit(), predict=svm5_predict,
                 about="guarded red-ring alignment + today's stage-1 features and model"),
}


def ring_anchor_features(img, crop=0.15):
    """ring + the zero-aligned left-digit block (opinions.anchor_feat, on the unaligned photo):
    stage 1 can then see whether a '0' and a digit are there (Speed 30 vs No trucks under glare)."""
    import numpy as np
    from exploration.opinions import anchor_feat
    return np.concatenate([ring_aligned(img, crop), anchor_feat(img, crop)])


S1VARIANTS["ring_anc"] = dict(name="ring_anc", feature=ring_anchor_features, fit=svm5_fit(), predict=svm5_predict,
                              about="ring + zero-aligned digit block in stage 1")
