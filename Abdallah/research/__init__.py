"""
research — how the final pipeline was chosen. Nothing here runs at grading time.

    evaluate.py      grouped cross-validation of the full two-stage pipeline + stress test
    experiments.py   named full-pipeline comparisons (confirm, confirm2, confirm3 ...)
    sweep.py         fast one-factor-at-a-time screening (~200 variants)
    methods.py       round-3 alternatives: image clean-up, other features and classifiers,
                     digit transplant
    variants.py      every feature set the experiments name (old ones kept as they ran)
    cascade.py       the two-stage classifier with all the options that were tried
    error_gallery.py contact sheet of the images still classified wrong
    challenge.py     frozen challenge set of unfamiliar defects (round 4)
    results/         every result file (JSON); Docs/README.md section 7 summarises them

Run from the Abdallah folder as modules, e.g.

    python -m research.sweep --data "<Training Set>" --stage features3 --tag myrun
    python -m research.experiments --data "<Training Set>" --which confirm3 --seeds 3
"""
