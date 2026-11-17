# Traffic Sign Recognition — Ali's Module
**Course:** CMPG431 / Classical Computer Vision Traffic Sign Classification  
**Target:** GTSRB Subsets (Classes 0: Speed 20, 1: Speed 30, 2: No Heavy Trucks, 3: Warning Triangle, 4: Ahead Only)  
**Evaluated Performance:** **98.50% ± 0.35% Mean Accuracy** across 10 Independent Splits (10,500 Held-Out Samples, Only 158 Errors)  

---

## 📂 Directory Layout

```
ali/
├── docs/                                  # Comprehensive Scientific & Defense Reports
│   ├── master_presentation_and_defense_report.md  # MASTER REPORT & VIDEO PRESENTATION SCRIPT
│   ├── ten_seeds_benchmark_report.md             # 10-Split statistical validation & ledger
│   ├── adversarial_stress_benchmark_report.md    # Abdullah head-to-head stress audit
│   ├── control_panel_experiments_report.md       # Empirical parameter ablation report
│   ├── misclassified_samples_gallery.png         # 16-sample failure archetype visual gallery
│   └── readme.md                                 # This overview
│
├── models/                                # Serialized Scikit-Learn Pipelines
│   ├── model.joblib                              # ACTIVE CHAMPION (4,998-D Option A Model)
│   └── champion_backup_9886.joblib               # SAFETY BACKUP (4,992-D Run 12 Model)
│
├── notebooks/                             # Interactive Jupyter Cockpits
│   ├── traffic_sign_master_pipeline.ipynb        # Master Interactive Pipeline (Sections 1-9)
│   ├── traffic_sign_forensic_eda.ipynb           # 6,960-Sample Forensic EDA Notebook
│   └── traffic_sign_eda_clean.ipynb              # Clean Reference EDA
│
├── outputs/                               # Diagnostic export plots & predictions
│   └── test_predict_output.csv                   # Validated autograder prediction output
│
├── results/                               # Multi-Split Experiment Tracking System
│   ├── all_10_splits_missed_samples.csv          # Metadata ledger of all 158 error samples
│   ├── ten_seeds_benchmark_results.json          # Full raw metrics across all 10 splits
│   ├── stress_benchmark_results.json             # Adversarial stress test JSON metrics
│   ├── history_summary.csv                       # Master leaderboard across configurations
│   └── experiments/                              # Grouped experiment logs per run
│
├── scripts/                               # Maintenance & Reproduction Scripts
│   ├── run_10_seeds_benchmark.py                 # Reproduces full 10-seed benchmark
│   ├── run_stress_benchmark.py                   # Reproduces Abdullah stress benchmark
│   └── generate_master_notebook.py               # Regenerates the master interactive notebook
│
├── splits/                                # 10 Audited Leak-Free Split Versions
│   ├── split_1/ ... split_10/                    # Each contains test.csv (15%) + fold_1_train.csv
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
│   └── test_option_a.py                          # Option A & Spatial Disc feature tests
│
└── predict.py                             # Official Autograder Submission CLI Entrypoint
```

---

## 🚀 Quick Execution Guide

```bash
# 1. Run all unit tests (22 tests, 100% pass)
/home/goldenhero/.venvs/imageprocessing/bin/python -m unittest discover ali/tests

# 2. Run inference via autograder CLI
/home/goldenhero/.venvs/imageprocessing/bin/python ali/predict.py --input-dir data_set/0 --output-csv predictions.csv

# 3. Reproduce the full 10-seed benchmark
/home/goldenhero/.venvs/imageprocessing/bin/python ali/scripts/run_10_seeds_benchmark.py
```
