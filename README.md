# Image Processing Project

> **This is the `archive` branch (since 2026-11-22):** everything the team built before the Phase 0
> submission. The submission itself is on `main`. Work on this branch with
> `git pull origin archive`, not `main`.

## Where to put the image data on this branch

All image data is in the team Drive folder `images`:
https://drive.google.com/drive/folders/1EwUIqaFRrGDa415ywG5klnJbd9ywT7Gg?usp=sharing
(it holds `training_set/`, `gtsrb_original_train/`, `outside_tests/`; git ignores all of them).

```
<repo root>/
  Training_Set/            <- a copy of images/training_set   (root code, George/, ali/ notebooks)
    0 ... 4/*.png
  Abdallah/
    images/                <- the whole Drive folder "images"  (Abdallah's research and comparison)
      training_set/
      gtsrb_original_train/
      outside_tests/
```

1. Download the Drive folder `images` ("Download all" gives a zip) and unzip it into `Abdallah/`,
   so you get `Abdallah/images/training_set/...`.
2. Copy `Abdallah/images/training_set` to the repository root and rename the copy `Training_Set`.

---

## Required Links:

[Training Set](https://drive.google.com/file/d/17ViFAyf-E0ILuVN4ax00aRdBBcF2Zbw-/view)

[Submission Template (.py files and _model file found in root directory)](https://drive.google.com/file/d/1OCOUS7-zPOPg24X-zjFEqHO4Y4qXYilV/view)

---

## Instructions:

Read the [`brief_explained_and_techniques.md`](./Docs/brief_explained_and_techniques.md) and the [`implementation_plan.md`](./Docs/implementation_plan.md) in the `Docs/` directory to understand the project requirements and the techniques to be used, then do the following steps:

1. Download the training set from the link above and place it in the root directory of this project. The training set should be named `Training_Set` as argparse doesn't like files with spaces

2. Execute the following commands to setup the python environment

```bash
    python -m venv venv
    pip install -r req.txt
```

3. Always pull the latest changes from the repository before starting your work. Use the following command to pull the latest changes:

```bash
    git pull origin main
```
