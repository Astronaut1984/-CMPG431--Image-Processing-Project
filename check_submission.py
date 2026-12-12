"""
check_submission.py - run predict.py exactly as the autograder does, then check the CSV.

    python check_submission.py                      # uses samples/ (25 photos + 1 non-image file)
    python check_submission.py --input-dir <folder> # any folder; scored if it has expected.csv

Checks the brief's rules (section 5): header file_name,class; one row per .png and nothing
else; full file names; integer labels 0-6; same answers when run twice. If the folder has an
expected.csv (file_name,class), it also prints accuracy, weighted F1 and the mistakes.
Exit code 0 = every check passed.
"""
import argparse
import csv
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent


def run_predict(input_dir, out_csv):
    cmd = [sys.executable, str(HERE / "predict.py"), "--input-dir", str(input_dir), "--output-csv", str(out_csv)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"FAIL: predict.py crashed (exit {r.returncode})\n{r.stderr}")
    return r.stderr.strip()


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=pathlib.Path, default=HERE / "samples")
    args = ap.parse_args()
    pngs = sorted(p.name for p in args.input_dir.iterdir() if p.is_file() and p.name.endswith(".png"))
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        a, b = pathlib.Path(tmp) / "a.csv", pathlib.Path(tmp) / "b.csv"
        warnings = run_predict(args.input_dir, a)
        run_predict(args.input_dir, b)
        header, rows = read_csv(a)
        same_twice = a.read_bytes() == b.read_bytes()

    if header != ["file_name", "class"]:
        problems.append(f"header is {header}, must be ['file_name', 'class']")
    names = [r[0] for r in rows]
    if sorted(names) != pngs:
        problems.append(f"rows ({len(names)}) do not match the .png files ({len(pngs)})")
    bad = [r for r in rows if len(r) != 2 or r[1] not in {"0", "1", "2", "3", "4", "5", "6"}]
    if bad:
        problems.append(f"{len(bad)} rows without an integer label 0-6, e.g. {bad[:3]}")
    if not same_twice:
        problems.append("two runs gave different CSV files")
    if warnings:
        print("predict.py warnings:\n" + warnings)

    print(f"{len(rows)} rows for {len(pngs)} .png files; "
          f"{sum(1 for p in args.input_dir.iterdir() if p.is_file()) - len(pngs)} other files ignored")
    truth_file = args.input_dir / "expected.csv"
    if truth_file.exists() and not bad:
        truth = dict(read_csv(truth_file)[1])
        scored = [(int(truth[n]), int(c)) for n, c in rows if n in truth]
        right = sum(t == p for t, p in scored)
        f1 = 0.0
        for c in range(7):
            tp = sum(t == c and p == c for t, p in scored)
            fp = sum(t != c and p == c for t, p in scored)
            fn = sum(t == c and p != c for t, p in scored)
            support = tp + fn
            if support:
                f1 += support * (2 * tp / (2 * tp + fp + fn))
        print(f"accuracy {right}/{len(scored)} = {right / len(scored):.2%}, weighted F1 {f1 / len(scored):.4f}")
        for n, c in rows:
            if n in truth and truth[n] != c:
                print(f"  wrong: {n} true {truth[n]}, predicted {c}")
    if problems:
        print("FAIL:\n  " + "\n  ".join(problems))
        sys.exit(1)
    print("PASS: the CSV follows the submission contract")


if __name__ == "__main__":
    main()
