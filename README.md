# Image Processing Project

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
    pip install -r requirements.txt
```

   `requirements.txt` is what the autograder installs (brief §5.3). `req.txt` holds the same pins for the course's grading-notebook route. Install anything else you need for your own experiments separately; don't add it to these files unless the submitted pipeline needs it.

3. Always pull the latest changes from the repository before starting your work. Use the following command to pull the latest changes:

```bash
    git pull origin main
```

---

## Submission (what the autograder runs)

```bash
python predict.py --input-dir <test images> --output-csv predictions.csv
```

- The root `predict.py` only runs [`Abdallah/predict.py`](./Abdallah/predict.py), which loads `Abdallah/model.joblib`. One copy of the code and the model.
- Design, every experiment and the final scores: [`Abdallah/Docs/README.md`](./Abdallah/Docs/README.md).
- `_model.py` and `model.zip` are the course template's mock model. Nothing uses them any more.
- Checked locally (Python 3.13, same package versions): only `.png` files are read, junk and broken files don't crash it, the CSV header is `file_name,class`, and two runs give identical output.
