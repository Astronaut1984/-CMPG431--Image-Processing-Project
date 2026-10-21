"""
predict.py — grader entry point at the repository root.

    python predict.py --input-dir <test images folder> --output-csv predictions.csv

The pipeline lives in Abdallah/ (features.py, model.py, model.joblib, predict.py).
This file only runs Abdallah/predict.py with the same two arguments, so there is
one copy of the code and one copy of the model. Design and results:
Abdallah/Docs/README.md.
"""

import pathlib
import runpy

if __name__ == "__main__":
    runpy.run_path(str(pathlib.Path(__file__).resolve().parent / "Abdallah" / "predict.py"),
                   run_name="__main__")
