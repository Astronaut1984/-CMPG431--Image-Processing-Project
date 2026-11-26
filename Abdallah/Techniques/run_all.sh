# one heavy job at a time, in order
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
for p in feat ring copies; do py -3.13 round1.py $p >> results/round1_$p.log 2>&1; done
py -3.13 round2.py >> results/round2.log 2>&1
