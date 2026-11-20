"""The comparison runners share the laptop with the user's own apps and the exploration session, so every
process started from this package (2026-11-20, the user: "optimize memory, CPU, GPU usages"):
- caps the math libraries at 8 threads (of 20); this must happen before numpy loads, hence here;
- runs at below-normal priority, so the user's apps always get the CPU first.
Neither changes any result, only speed."""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")

if sys.platform == "win32":
    import ctypes

    _k = ctypes.windll.kernel32
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL_PRIORITY_CLASS
