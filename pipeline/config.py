"""
config.py — the shared settings. M2's own settings (its readers and judge) are at the top of m2.py.

Each value was chosen by experiment; the reasons are in pipeline_explained.ipynb.
"""

CLASS_NAMES = {
    0: "Speed limit 20",
    1: "Speed limit 30",
    2: "No heavy trucks",
    3: "Priority at intersection",
    4: "Go straight",
    5: "Stop",
    6: "Uneven Road",
}

# ---------------------------------------------------------------- preprocessing
CROP = 0.15          # fraction cut from EACH edge: GTSRB keeps ~10% background around the sign
SIGN_SIZE = 48       # stage 1 looks at the whole sign at 48 x 48 pixels
DIGIT_SIZE = 64      # stage 2 zooms the sign to 64 x 64 to read the digits

# ---------------------------------------------------------------- classifier
SVM_C = 10.0         # RBF SVM regularisation, both stages
PCA_DIMS = 192       # numbers kept by PCA before each SVM
SPECIALIST_GAMMA = 2.0   # the Speed 20 vs 30 SVM uses 2 x the usual RBF gamma (a more detailed boundary)
PAIR = (0, 1)        # stage 2 re-decides every image stage 1 calls Speed 20 or Speed 30
FALLBACK_LABEL = 1   # label for an unreadable image: Speed 30, the most common class
COMBINER_C = 1.0     # regularisation of the logistic model weighing stage 1 vs the specialist

# ---------------------------------------------------------------- training data
K_RARE = 10                  # extra jittered copies of each Speed 20 image (only 7 real signs)
K_DEFECT = 1                 # copies of every image with one synthetic defect (glare, blur, ...)
MULTI_CROPS = (0.12, 0.18)   # every image again with a smaller and a larger border crop
