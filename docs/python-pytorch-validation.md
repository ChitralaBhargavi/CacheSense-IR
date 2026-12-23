# Python and PyTorch GEMM Validation

The `cachesense_gemm` shared library exposes the existing FP64 naive, blocked,
and SIMD GEMM implementations through a C-compatible, row-major API. The
Python validator compares each implementation with CPU `torch.matmul`.

## Build the Windows DLL

From an MSYS2 UCRT64 terminal:

```sh
cd /c/CacheSense-IR
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

The shared library is written to `build/cachesense_gemm.dll`. The `cachesense`
demo and `gemm_benchmark` executable are built by the same command.

## Install Python dependencies and validate

Use a regular Windows Python installation (not the MSYS2 Python runtime) with
NumPy and PyTorch available. In PowerShell:

```powershell
py -3 -m pip install numpy torch
$env:PATH = "C:\msys64\ucrt64\bin;" + $env:PATH
py -3 .\python\validate_gemm.py
```

Adding the UCRT64 directory to `PATH` allows Python to resolve the DLL's GCC
runtime dependencies. To specify another DLL location or change comparison
tolerances:

```powershell
py -3 .\python\validate_gemm.py --library .\build\cachesense_gemm.dll `
  --atol 1e-10 --rtol 1e-10 --block-size 64
```

It tests the 16, 64, 128, and 256 square cases, plus rectangular shapes whose
dimensions exercise partial tiles and SIMD tails. NumPy's seeded generator
makes the input matrices deterministic. Each implementation/test pair reports
PASS or FAIL along with maximum and mean absolute error. The C wrapper reports
invalid dimensions and block sizes as status codes instead of allowing C++
exceptions to cross the ABI.
