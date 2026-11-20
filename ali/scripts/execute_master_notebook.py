"""
================================================================================
SCRIPT: ali/scripts/execute_master_notebook.py
================================================================================
Role:
    Executes ali/notebooks/traffic_sign_master_pipeline.ipynb cell-by-cell
    using nbclient.NotebookClient, ensuring all outputs (plots, tables,
    matrices, galleries, markdown, printouts) are permanently saved into the
    notebook file for presentation and video walkthrough.
================================================================================
"""

import sys
import time
from pathlib import Path
import nbformat
from nbclient import NotebookClient

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
NOTEBOOK_PATH = REPO_ROOT / "ali" / "notebooks" / "traffic_sign_master_pipeline.ipynb"

def run_notebook():
    if not NOTEBOOK_PATH.is_file():
        raise FileNotFoundError(f"Notebook not found at: {NOTEBOOK_PATH}")

    print(f"Loading notebook: {NOTEBOOK_PATH}")
    with open(NOTEBOOK_PATH, "r", encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)

    total_cells = len(nb.cells)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    print(f"Total Cells: {total_cells} (Code Cells: {len(code_cells)})")

    client = NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO_ROOT)}}
    )

    start_time = time.time()
    print("Beginning notebook execution across all cells...")

    try:
        client.execute()
        elapsed = time.time() - start_time
        print(f"✓ Notebook successfully executed in {elapsed:.1f} seconds!")

        with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"✓ Executed notebook saved to: {NOTEBOOK_PATH}")

    except Exception as e:
        print(f"\n❌ Error during execution: {e}", file=sys.stderr)
        # Still write whatever executed successfully
        with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        raise e

if __name__ == "__main__":
    run_notebook()

