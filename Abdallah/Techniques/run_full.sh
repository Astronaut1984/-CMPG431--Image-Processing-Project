export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")/.."
for c in "$@"; do py -3.13 -m Techniques.full $c >> Techniques/results/full_$c.log 2>&1; done
