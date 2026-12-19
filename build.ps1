# build.ps1 - builds the three versions into bin\ with g++ (MSYS2 UCRT64) and MS-MPI.
$ErrorActionPreference = "Stop"
$root   = $PSScriptRoot
$mpiInc = "C:\Program Files (x86)\Microsoft SDKs\MPI\Include"
$mpiLib = "C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64\msmpi.lib"
$flags  = @("-O2", "-std=c++17", "-Wall", "-Wno-unused-function")

New-Item -ItemType Directory -Force "$root\bin", "$root\output" | Out-Null

Write-Host "Building sequential..."
g++ @flags "$root\src\sequential.cpp" -o "$root\bin\sequential.exe"
if ($LASTEXITCODE) { throw "sequential build failed" }

Write-Host "Building openmp..."
g++ @flags -fopenmp "$root\src\openmp.cpp" -o "$root\bin\openmp.exe"
if ($LASTEXITCODE) { throw "openmp build failed" }

Write-Host "Building mpi..."
g++ @flags -I"$mpiInc" "$root\src\mpi.cpp" "$mpiLib" -o "$root\bin\mpi.exe"
if ($LASTEXITCODE) { throw "mpi build failed" }

Write-Host "Done: bin\sequential.exe, bin\openmp.exe, bin\mpi.exe"
