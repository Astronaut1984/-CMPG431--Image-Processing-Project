"""
This is a simple program that finds the different properties of the different image classes
"""

import os
from pprint import pp
from PIL import Image
from pathlib import Path
from collections import Counter, defaultdict

CUR_DIR = os.path.dirname(os.path.abspath(__file__))

training_set_candidates = (
    Path(CUR_DIR) / "data_set",
    Path(CUR_DIR) / "Training_Set",
    Path(CUR_DIR) / "Training Set",
)
training_set_dir = next(
    (path for path in training_set_candidates if path.is_dir()),
    None,
)
if training_set_dir is None:
    expected = " or ".join(f"'{path.name}'" for path in training_set_candidates)
    raise FileNotFoundError(
        f"Training set directory not found. Expected {expected} in {CUR_DIR}."
    )

directories = [
    os.path.join(training_set_dir, name)
    for name in os.listdir(training_set_dir)
    if os.path.isdir(os.path.join(training_set_dir, name))
]

# Image count per class
image_count = [
    len(
        [
            name
            for name in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, name))
        ]
    )
    for directory in directories
]

pp([f"{directory}: {image_c}" for directory, image_c in zip(directories, image_count)])

# Check if Opaque RGB
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
CHECK_OPAQUE = True  # set False for a faster header-only scan

def has_alpha(img):
    return img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info

def alpha_is_used(img):
    """True if any pixel is actually not fully opaque."""
    rgba = img.convert("RGBA")
    lo, _ = rgba.getchannel("A").getextrema()
    return lo < 255

mode_counts = Counter()
alpha_files = defaultdict(list)    # mode -> files with alpha
used_alpha = []                    # files where alpha is non-opaque
examples = defaultdict(list)
broken = []

for p in training_set_dir.rglob("*"):
    if p.suffix.lower() not in EXTS:
        continue
    try:
        with Image.open(p) as img:
            mode = img.mode
            mode_counts[mode] += 1
            if len(examples[mode]) < 5:
                examples[mode].append(p)
            if has_alpha(img):
                alpha_files[mode].append(p)
                if CHECK_OPAQUE and alpha_is_used(img):
                    used_alpha.append(p)
    except Exception as e:
        broken.append((p, str(e)))

total = sum(mode_counts.values())
n_alpha = sum(len(v) for v in alpha_files.values())

print(f"Scanned {total} images\n")
for mode, n in mode_counts.most_common():
    print(f"{mode:6} {n:8}  ({n / total:.1%})")

print(f"\nImages with alpha: {n_alpha}")
for mode, files in alpha_files.items():
    print(f"  {mode}: {len(files)}  e.g. {files[0]}")
if CHECK_OPAQUE and n_alpha:
    print(f"Of those, {len(used_alpha)} have real transparency (not fully opaque)")

print("\nAll plain RGB, no alpha." if set(mode_counts) == {"RGB"} and n_alpha == 0
      else "\nNot all plain RGB. Examples of other modes:")
for mode, files in examples.items():
    if mode != "RGB":
        print(f"  {mode}: {[str(f) for f in files]}")

if broken:
    print(f"\n{len(broken)} unreadable files:")
    for p, e in broken[:10]:
        print(f"  {p}: {e}")
