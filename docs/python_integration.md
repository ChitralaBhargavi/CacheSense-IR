# Python and C++ GEMM Integration

CacheSense-IR exposes the existing C++ FP64 GEMM implementations through a
small C ABI shared library. Python uses `ctypes` to call this interface
directly; the multiplication algorithms remain implemented in C++.

## What the C ABI means

C++ normally uses name mangling and C++-specific types and calling conventions.
An `extern "C"` interface exports stable C-style function names and primitive
argument types, making those functions callable from Python's `ctypes`.
`gemm_c_api.h` accepts contiguous row-major `double` pointers and dimensions:
A is M x K, B is K x N, and the output is M x N. An algorithm selector chooses
naive, blocked, or SIMD GEMM; block size is used by the blocked and SIMD forms.
Status codes report success or invalid/general errors, while a thread-local
error-message function provides further details. C++ exceptions do not cross
the ABI boundary.

## How Python communicates with C++

`python/cachesense.py` checks that input matrices are two-dimensional NumPy
`float64` values, verifies compatible dimensions, ensures row-major contiguous
storage, and passes data pointers with `ctypes`. It does not silently convert
FP32 inputs to FP64. The shared library copies those buffers into the existing
C++ matrix representation, calls the existing GEMM implementation, and copies
the output into the supplied buffer.

## Numerical validation

`python/validate_pytorch.py` creates deterministic random FP64 matrices with
NumPy and computes reference outputs with CPU PyTorch `float64` matmul. It
tests naive, blocked, and SIMD outputs using configurable absolute and relative
tolerances. Each result includes maximum and mean absolute error and a
per-implementation PASS/FAIL status. Tests cover square and rectangular
dimensions, including edge tiles and SIMD tails.

## Build and run

From an MSYS2 UCRT64 terminal:

```sh
cd /c/CacheSense-IR
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/cachesense.exe
./build/gemm_benchmark.exe
```

Install NumPy and CPU PyTorch for the Windows Python interpreter:

```powershell
py -3 -m pip install numpy torch
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
py -3 .\python\validate_pytorch.py
```

The shared library is `build/cachesense_gemm.dll`. To override its path, seed,
tolerance, or the SIMD/block tile size:

```powershell
py -3 .\python\validate_pytorch.py `
  --library .\build\cachesense_gemm.dll `
  --seed 2026 --atol 1e-10 --rtol 1e-10 --block-size 64
```
