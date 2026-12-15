"""Check all three versions against an independent NumPy reference.

Reference = mean of the k x k neighbourhood with border replication
(numpy 'edge' padding), rounded to the nearest integer.

Run from the project root after build.ps1:  python tests/verify.py
"""
import os
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin")
OUT = os.path.join(ROOT, "output", "verify")
os.makedirs(OUT, exist_ok=True)


def load(path):
    im = Image.open(path)
    im = im.convert("L") if im.mode in ("L", "LA", "I", "I;16") else im.convert("RGB")
    return np.asarray(im)


def reference(img, k):
    r = k // 2
    a = img.astype(np.float64)
    if a.ndim == 2:
        a = a[:, :, None]
    p = np.pad(a, ((r, r), (r, r), (0, 0)), mode="edge")
    H, W = a.shape[:2]
    acc = np.zeros_like(a)
    for dy in range(k):
        for dx in range(k):
            acc += p[dy:dy + H, dx:dx + W]
    out = np.clip(np.floor(acc / (k * k) + 0.5), 0, 255).astype(np.uint8)
    return out[:, :, 0] if img.ndim == 2 else out


def run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{res.stdout}{res.stderr}")
    return res.stdout.strip()


CASES = [
    # image, kernel sizes, thread counts, process counts
    ("tiny_13x7.png", [1, 3, 5, 9, 15], [1, 3, 16], [1, 2, 3, 7, 16]),
    ("test.png", [3, 5, 9], [1, 4, 16], [1, 3, 8]),
    ("gray_6000x4000.png", [3, 7], [16], [5]),
]

failures = 0
checks = 0
for name, ks, threads, procs in CASES:
    src = os.path.join(ROOT, "images", name)
    img = load(src)
    for k in ks:
        ref = reference(img, k)
        runs = [("seq", [os.path.join(BIN, "sequential.exe")], [])]
        for t in threads:
            runs.append((f"omp t={t}", [os.path.join(BIN, "openmp.exe")], [str(t)]))
        for n in procs:
            mpi = ["mpiexec", "-n", str(n), os.path.join(BIN, "mpi.exe")]
            # MPI needs every strip to hold at least max(1, k//2) rows;
            # otherwise it must refuse cleanly instead of producing an image.
            if img.shape[0] // n < max(1, k // 2):
                res = subprocess.run(mpi + [src, os.path.join(OUT, "x.png"), str(k)],
                                     capture_output=True, text=True)
                checks += 1
                if res.returncode == 0 or "Too many processes" not in res.stdout:
                    print(f"FAIL {name} k={k} mpi n={n}: expected a clean refusal")
                    failures += 1
                continue
            runs.append((f"mpi n={n}", mpi, []))
        for label, exe, extra in runs:
            out = os.path.join(OUT, f"{os.path.splitext(name)[0]}_k{k}.png")
            run(exe + [src, out, str(k)] + extra)
            got = load(out)
            checks += 1
            if got.shape != ref.shape or not np.array_equal(got, ref):
                diff = np.abs(got.astype(int) - ref.astype(int)).max() if got.shape == ref.shape else "shape"
                print(f"FAIL {name} k={k} {label}: max diff {diff}")
                failures += 1
        print(f"ok   {name} k={k} ({len(runs)} runs)")

print(f"\n{checks - failures}/{checks} runs match the reference")
sys.exit(1 if failures else 0)
