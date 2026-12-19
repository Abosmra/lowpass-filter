# Parallel Low Pass Filter (Blurring) — CSE421 Project 1

Blurs an image by convolving it with a k×k low-pass (mean) kernel, where every weight is 1/k².
There are three versions: **sequential**, **OpenMP** and **MPI**.
The kernel size can be any odd number (the bonus), and the thread and process counts are set when you run the program.

## Layout

```
src/image.h        inputImage (read PNG/JPG/BMP) / createImage (save PNG)
src/filter.h       createKernel / blurPixel (shared by all three versions)
src/sequential.cpp sequential baseline
src/openmp.cpp     OpenMP version (shared memory)
src/mpi.cpp        MPI version (distributed memory)
third_party/       stb_image / stb_image_write (public-domain PNG/JPG I/O)
images/            input images
tests/verify.py    checks every version against an independent NumPy reference
tests/benchmark.py times every version, writes output/benchmark.csv
results/           measured times used in the report
build.ps1          builds bin/sequential.exe, bin/openmp.exe, bin/mpi.exe
```

## Build

Requires g++ (MSYS2 UCRT64) and Microsoft MPI (runtime + SDK).

```powershell
.\build.ps1
```

## Run

```powershell
# sequential:  <input> <output> [k]
bin\sequential.exe images\test.png output\seq.png 5

# OpenMP:      <input> <output> [k] [threads]
bin\openmp.exe images\test.png output\omp.png 5 8

# MPI:         mpiexec -n <processes> mpi <input> <output> [k]
mpiexec -n 4 bin\mpi.exe images\test.png output\mpi.png 5
```

Gray images stay gray, and colour images are blurred on each of the R, G and B channels separately.
The output is always saved as PNG.

## How it works

**Convolution.** Each output pixel is the weighted sum of the k×k neighbourhood around the same pixel in the input image.
The result is written to a separate output buffer, so every output pixel is independent of the others, and that is what makes the problem parallel.
**Border pixels** use border replication: a neighbour outside the image takes the value of the nearest edge pixel.

**Sequential.** Loops over every row and column and computes each pixel.

**OpenMP.** Uses `#pragma omp parallel for collapse(2) schedule(static)` over the row and column loops.
`collapse(2)` turns the H×W pixels into one pool of iterations for the threads to share.
Threads only read the input and each writes different pixels, so no `critical` or `atomic` sections are needed.
The schedule is `static`, because every pixel takes the same work. To compare schedules, edit the pragma to `schedule(dynamic, 5)` or `schedule(guided)` and rebuild.

**MPI.**
1. Rank 0 reads the image and broadcasts its width, height, channel count and k (`MPI_Bcast`).
2. The rows are split into contiguous strips, one per process. Strip sizes differ by at most one row, so H does not have to divide evenly by p. The strips are sent with `MPI_Scatterv`.
3. **Halo exchange.** To blur the top and bottom rows of its strip, a process also needs r = k/2 rows from the strips above and below it.
   Neighbours swap these rows with two `MPI_Sendrecv` calls (Lab 6), which cannot deadlock. The first and last processes use `MPI_PROC_NULL` for the missing neighbour.
   Because the halo comes only from direct neighbours, every strip must have at least r rows. If it doesn't, the program prints "Too many processes" and stops.
4. Each process blurs its own rows.
5. `MPI_Gatherv` collects the strips on rank 0, which saves the image.

## Verify and benchmark

The large test images are not in git. Create them once first:

```powershell
python tests\make_images.py
python tests\verify.py      # every version, many k / thread / process counts vs. NumPy
python tests\benchmark.py images\large_6000x4000.png 3,7,15
```
