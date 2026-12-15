"""Time the three versions for the report.

Each configuration runs REPEATS times; the median time is kept. Times cover
only the filtering (plus scatter/gather for MPI), not reading/writing files.

Usage (from project root, after build.ps1):
    python tests/benchmark.py [image] [k1,k2,...]
    python tests/benchmark.py images/large_6000x4000.png 3,7,15
Writes output/benchmark.csv and prints a table with speedup and efficiency.
"""
import csv
import os
import re
import statistics
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin")
IMAGE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "images", "large_6000x4000.png")
KERNELS = [int(k) for k in (sys.argv[2] if len(sys.argv) > 2 else "3,7,15").split(",")]
WORKERS = [1, 2, 4, 8, 16]
REPEATS = 3
OUT_IMG = os.path.join(ROOT, "output", "bench.png")


def timed(cmd):
    times = []
    for _ in range(REPEATS):
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        times.append(float(re.search(r"Time: ([\d.]+) ms", res.stdout).group(1)))
    return statistics.median(times)


rows = []
for k in KERNELS:
    seq = timed([os.path.join(BIN, "sequential.exe"), IMAGE, OUT_IMG, str(k)])
    rows.append(("sequential", k, 1, seq))
    for n in WORKERS:
        rows.append(("openmp", k, n, timed([os.path.join(BIN, "openmp.exe"), IMAGE, OUT_IMG, str(k), str(n)])))
    for n in WORKERS:
        rows.append(("mpi", k, n, timed(["mpiexec", "-n", str(n), os.path.join(BIN, "mpi.exe"), IMAGE, OUT_IMG, str(k)])))

os.makedirs(os.path.join(ROOT, "output"), exist_ok=True)
with open(os.path.join(ROOT, "output", "benchmark.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["version", "kernel", "workers", "time_ms", "speedup", "efficiency"])
    print(f"Image: {os.path.basename(IMAGE)}   (median of {REPEATS} runs)\n")
    print(f"{'version':<11}{'kernel':>7}{'workers':>9}{'time ms':>11}{'speedup':>9}{'effic.':>8}")
    for version, k, n, t in rows:
        base = next(r[3] for r in rows if r[0] == "sequential" and r[1] == k)
        sp = base / t
        w.writerow([version, k, n, f"{t:.2f}", f"{sp:.2f}", f"{sp / n:.2f}"])
        print(f"{version:<11}{k:>7}{n:>9}{t:>11.1f}{sp:>9.2f}{sp / n:>8.2f}")
