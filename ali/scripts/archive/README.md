# Archived Development & Experiment Scripts
`ali/scripts/archive/`

This archive preserves intermediate development scripts and experimental trial runners used during earlier milestones.

## Archived Scripts Inventory

1. `train_baseline.py`: Initial Linear SVM baseline training script on Split 1.
2. `run_control_experiments.py`: Script evaluating baseline vs adaptive vs global preprocessing modes across early folds.
3. `tune_model_params.py`: Script exploring parameter grids for CatBoost, SVM, and Random Forest models.
4. `run_ablation_option1.py`: Feature ablation script assessing individual modal feature drops.
5. `test_option_a.py`: Initial experimental test harness validating the 6-D Spatial Disc Color extractor.

---

## Active Operational Scripts (`ali/scripts/`)

The core operational workflow is powered by the 5 production scripts in `ali/scripts/`:

1. `generate_splits.py`: Generates the 10 camera-track-stratified, disjoint test splits (`split_1` to `split_10`).
2. `run_10_seeds_benchmark.py`: Runs the complete 10-seed benchmark (10,500 held-out evaluations) on Option A.
3. `run_stress_benchmark.py`: Evaluates adversarial robustness across 5 stress conditions comparing Ali vs Abdullah.
4. `generate_master_notebook.py`: Synthesizes and writes the 32-cell master presentation notebook.
5. `execute_master_notebook.py`: Executes the master notebook cell-by-cell and pre-renders all outputs.
