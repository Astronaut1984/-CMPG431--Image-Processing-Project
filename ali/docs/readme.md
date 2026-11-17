# Traffic Sign Recognition — Ali's Module
**Course:** CMPG431 / Classical Computer Vision Traffic Sign Classification  
**Target:** GTSRB Subsets (Classes 0: Speed 20, 1: Speed 30, 2: No Heavy Trucks, 3: Warning Triangle, 4: Ahead Only)  
**Evaluated Performance:** **98.50% ± 0.35% Mean Accuracy** across 10 Independent Splits (10,500 Held-Out Samples, Only 158 Errors)  
**Deployed Champion Architecture:** **Option A** (4,998 Dimensions, CatBoost GPU Balanced)

---

## 📂 Clean & Organized Directory Layout

```
ali/
├── docs/                                  # Comprehensive Scientific & Defense Reports
│   ├── readme.md                                 # Master documentation index
│   ├── master_presentation_and_defense_report.md  # MASTER DEFENSE REPORT & VIDEO SCRIPT
│   ├── experiment_history_summary.md             # COMPLETE CHRONOLOGICAL EXPERIMENTAL PROGRESSION
│   ├── ten_seeds_benchmark_report.md             # 10-Split statistical validation & ledger
│   ├── adversarial_stress_benchmark_report.md    # Abdullah head-to-head stress audit
│   ├── misclassified_samples_gallery.png         # 16-sample failure archetype visual gallery
│   └── archive/                                  # Preserved exploratory & early design documents
│       ├── pipeline_architecture_plan.md
│       ├── rules_and_approach.md
│       ├── eda_proven_components_inventory.md
│       ├── control_panel_experiments_report.md
│       └── confusion_matrices_and_ablation_study.md
│
├── models/                                # Serialized Scikit-Learn Pipelines
│   ├── model.joblib                              # ACTIVE CHAMPION (4,998-D Option A Model)
│   └── champion_backup_9886.joblib               # SAFETY BACKUP (4,992-D Model)
│
├── notebooks/                             # Interactive Jupyter Cockpits
│   ├── traffic_sign_master_pipeline.ipynb        # Master Interactive Pipeline (32 Cells, Fully Executed)
│   ├── traffic_sign_forensic_eda.ipynb           # Forensic Exploratory Data Analysis Notebook
│   └── traffic_sign_eda_clean.ipynb              # Clean Reference EDA
│
├── outputs/                               # Diagnostic export plots & predictions
│   └── test_predict_output.csv                   # Validated autograder prediction output
│
├── results/                               # Multi-Split Experiment Tracking System
│   ├── history_summary.csv                       # Master tabular leaderboard across all configurations
│   ├── all_10_splits_missed_samples.csv          # Metadata ledger of all 158 error samples
│   ├── ten_seeds_benchmark_results.json          # Full raw metrics across all 10 splits
│   ├── stress_benchmark_results.json             # Adversarial stress test JSON metrics
│   ├── README.md                                 # Results documentation & metrics guide
│   ├── experiments/                              # Grouped experiment logs per run
│   └── archive/                                  # Archived intermediate experiment JSONs
│       ├── control_panel_experiments_results.json
│       ├── option1_ablation_results.json
│       └── tuning_experiments_results.json
│
├── scripts/                               # Maintenance & Reproduction Scripts
│   ├── generate_splits.py                        # Generates the 10 camera-track-stratified splits
│   ├── run_10_seeds_benchmark.py                 # Reproduces full 10-seed benchmark (10,500 tests)
│   ├── run_stress_benchmark.py                   # Reproduces Abdullah stress benchmark
│   ├── generate_master_notebook.py               # Generates the 32-cell master presentation notebook
│   ├── execute_master_notebook.py                # Executes the notebook cell-by-cell with nbclient
│   └── archive/                                  # Archived intermediate development scripts
│       ├── train_baseline.py
│       ├── run_control_experiments.py
│       ├── tune_model_params.py
│       ├── run_ablation_option1.py
│       └── test_option_a.py
│
├── splits/                                # 10 Audited Leak-Free Split Versions
│   ├── split_1/ ... split_10/                    # Each contains test.csv (15%) + train/val folds
│
├── src/                                   # Core Modular Engine (ali.src)
│   ├── __init__.py
│   ├── foundations.py                            # Aspect-preserving letterbox normalizer
│   ├── user_config.py                            # High-level executive cockpit configuration
│   ├── config.py                                 # Typed master ControlPanel
│   ├── vision_config.py                          # Computer vision thresholds & filter parameters
│   ├── diagnostics.py                            # Quantitative optical illness probes
│   ├── preprocessing.py                          # Optical cures & selective gamma auto-scaler
│   ├── features.py                               # 4,998-D feature extractors & smart disk cache
│   ├── models.py                                 # Pipeline builder, GPU CatBoost & evaluators
│   ├── tuning.py                                 # Hyperparameter grid search engine
│   ├── tracker.py                                # Experiment telemetry & metric logging
│   └── augmentation.py                           # Synthetic defect & stress generators
│
├── tests/                                 # Automated Regression Suite (22/22 Passing)
│   └── ...                                       # Unit test suite covering all modules
│
└── predict.py                             # Official Autograder Submission CLI Entrypoint
```

---

## 🚀 Quick Execution Guide

```bash
# 1. Run all unit tests (22 tests, 100% pass in ~1.3s)
/home/goldenhero/.venvs/imageprocessing/bin/python -m unittest discover ali/tests

# 2. Run inference via autograder CLI entrypoint
/home/goldenhero/.venvs/imageprocessing/bin/python ali/predict.py --input-dir data_set/0 --output-csv predictions.csv

# 3. Reproduce the full 10-seed benchmark (10,500 held-out evaluations)
/home/goldenhero/.venvs/imageprocessing/bin/python ali/scripts/run_10_seeds_benchmark.py

# 4. Regenerate & execute the master interactive presentation notebook
/home/goldenhero/.venvs/imageprocessing/bin/python ali/scripts/generate_master_notebook.py
/home/goldenhero/.venvs/imageprocessing/bin/python ali/scripts/execute_master_notebook.py
```
