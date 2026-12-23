#!/usr/bin/env python3
"""Compare the CacheSense-IR C++ GEMM implementations with PyTorch FP64."""

import argparse
import ctypes
import os
import sys
from pathlib import Path

try:
    import numpy as np
    import torch
except ImportError as error:
    raise SystemExit(
        "Missing Python dependency. Install the validator requirements with "
        "'python -m pip install numpy torch'."
    ) from error


SUCCESS = 0
INVALID_ARGUMENT = 1
_DLL_DIRECTORY_HANDLES = []


def load_library(path: Path) -> ctypes.CDLL:
    if hasattr(os, "add_dll_directory"):
        search_directories = [path.parent]
        search_directories.extend(
            Path(entry) for entry in os.environ.get("PATH", "").split(os.pathsep) if entry
        )
        for directory in search_directories:
            if directory.is_dir():
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))

    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(f"Could not load shared library '{path}': {error}") from error

    size_t = ctypes.c_size_t
    double_pointer = ctypes.POINTER(ctypes.c_double)

    library.cachesense_gemm_naive.argtypes = [
        double_pointer, double_pointer, double_pointer, size_t, size_t, size_t
    ]
    library.cachesense_gemm_naive.restype = ctypes.c_int

    for function_name in ("cachesense_gemm_blocked", "cachesense_gemm_simd"):
        function = getattr(library, function_name)
        function.argtypes = [
            double_pointer, double_pointer, double_pointer,
            size_t, size_t, size_t, size_t
        ]
        function.restype = ctypes.c_int

    library.cachesense_gemm_last_error.argtypes = []
    library.cachesense_gemm_last_error.restype = ctypes.c_char_p
    return library


def error_message(library: ctypes.CDLL) -> str:
    message = library.cachesense_gemm_last_error()
    return message.decode("utf-8", errors="replace") if message else "No error details."


def call_cpp(library: ctypes.CDLL, implementation: str, a: np.ndarray,
             b: np.ndarray, block_size: int) -> np.ndarray:
    m, k = a.shape
    b_rows, n = b.shape
    if k != b_rows:
        raise ValueError(f"Incompatible input shapes: {a.shape} and {b.shape}")

    output = np.empty((m, n), dtype=np.float64, order="C")
    a_pointer = a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    b_pointer = b.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    output_pointer = output.ctypes.data_as(ctypes.POINTER(ctypes.c_double))

    if implementation == "Naive":
        status = library.cachesense_gemm_naive(
            a_pointer, b_pointer, output_pointer, m, n, k
        )
    else:
        function = (
            library.cachesense_gemm_blocked
            if implementation == "Blocked"
            else library.cachesense_gemm_simd
        )
        status = function(
            a_pointer, b_pointer, output_pointer, m, n, k, block_size
        )

    if status != SUCCESS:
        kind = "invalid argument" if status == INVALID_ARGUMENT else "C++ GEMM error"
        raise RuntimeError(f"{implementation} returned {kind}: {error_message(library)}")
    return output


def run_case(library: ctypes.CDLL, name: str, m: int, n: int, k: int,
             seed: int, atol: float, rtol: float,
             simd_block_size: int) -> bool:
    generator = np.random.default_rng(seed)
    a = np.ascontiguousarray(generator.standard_normal((m, k)), dtype=np.float64)
    b = np.ascontiguousarray(generator.standard_normal((k, n)), dtype=np.float64)
    torch_a = torch.from_numpy(a)
    torch_b = torch.from_numpy(b)
    reference = torch.matmul(torch_a, torch_b).numpy()

    configurations = [
        ("Naive", 0),
        ("Blocked", 16),
        ("Blocked", 32),
        ("Blocked", 64),
        ("Blocked", 128),
        ("SIMD", simd_block_size),
    ]
    all_passed = True

    for implementation, block_size in configurations:
        label = implementation if implementation == "Naive" else (
            f"{implementation} {block_size}"
        )
        try:
            result = call_cpp(library, implementation, a, b, block_size)
            difference = np.abs(result - reference)
            max_error = float(np.max(difference))
            mean_error = float(np.mean(difference))
            passed = bool(np.allclose(result, reference, atol=atol, rtol=rtol))
            detail = f"max_abs={max_error:.3e}, mean_abs={mean_error:.3e}"
        except (RuntimeError, ValueError) as error:
            passed = False
            detail = str(error)

        all_passed = all_passed and passed
        print(f"{name:<22} {label:<12} {'PASS' if passed else 'FAIL':<5} {detail}")

    return all_passed


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=None,
        help="Path to cachesense_gemm.dll (default: search in build directories).",
    )
    parser.add_argument(
        "--atol", type=float, default=1.0e-10,
        help="Absolute tolerance used by numpy.allclose (default: 1e-10).",
    )
    parser.add_argument(
        "--rtol", type=float, default=1.0e-10,
        help="Relative tolerance used by numpy.allclose (default: 1e-10).",
    )
    parser.add_argument(
        "--seed", type=int, default=2026,
        help="Base seed for deterministic test matrices (default: 2026).",
    )
    parser.add_argument(
        "--block-size", type=int, default=64,
        help="Block size used for SIMD GEMM (default: 64).",
    )
    parser.add_argument("--version", action="version", version="CacheSense-IR GEMM validator 1.0")
    parser.set_defaults(project_root=project_root)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.atol < 0 or args.rtol < 0 or args.block_size <= 0:
        print("Tolerances must be non-negative and block size must be positive.", file=sys.stderr)
        return 2

    if args.library is not None:
        library_path = args.library.resolve()
    else:
        candidates = [
            args.project_root / "build" / "cachesense_gemm.dll",
            args.project_root / "build" / "Release" / "cachesense_gemm.dll",
        ]
        library_path = next((path for path in candidates if path.is_file()), candidates[0])

    if not library_path.is_file():
        print(
            f"Shared library not found: {library_path}\n"
            "Build the project first, or pass --library with the DLL path.",
            file=sys.stderr,
        )
        return 2

    try:
        library = load_library(library_path)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 2

    print(f"Library: {library_path}")
    print(f"PyTorch: {torch.__version__} (CPU FP64)")
    print(f"Tolerance: atol={args.atol:g}, rtol={args.rtol:g}")
    print(f"{'Test':<22} {'Implementation':<12} {'Result':<5} Error metrics")

    tests = [
        ("square 16x16", 16, 16, 16),
        ("square 64x64", 64, 64, 64),
        ("square 128x128", 128, 128, 128),
        ("square 256x256", 256, 256, 256),
        ("rect 19x23x37", 19, 37, 23),
        ("rect 7x13x10", 7, 10, 13),
    ]
    all_passed = True
    for test_index, (name, m, n, k) in enumerate(tests):
        seed = args.seed + test_index
        all_passed = run_case(
            library, name, m, n, k, seed, args.atol, args.rtol,
            args.block_size
        ) and all_passed

    invalid_a = np.ones((1, 1), dtype=np.float64)
    invalid_b = np.ones((1, 1), dtype=np.float64)
    invalid_output = np.empty((1, 1), dtype=np.float64)
    status = library.cachesense_gemm_naive(
        invalid_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        invalid_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        invalid_output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        0, 1, 1,
    )
    invalid_passed = (
        status == INVALID_ARGUMENT and bool(library.cachesense_gemm_last_error())
    )
    print(
        f"{'invalid zero dimension':<22} {'C API':<12} "
        f"{'PASS' if invalid_passed else 'FAIL':<5} "
        f"{error_message(library) if not invalid_passed else 'rejected safely'}"
    )
    all_passed = all_passed and invalid_passed

    status = library.cachesense_gemm_blocked(
        invalid_a.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        invalid_b.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        invalid_output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        1, 1, 1, 0,
    )
    invalid_block_passed = (
        status == INVALID_ARGUMENT and bool(library.cachesense_gemm_last_error())
    )
    print(
        f"{'invalid block size':<22} {'C API':<12} "
        f"{'PASS' if invalid_block_passed else 'FAIL':<5} "
        f"{error_message(library) if not invalid_block_passed else 'rejected safely'}"
    )
    all_passed = all_passed and invalid_block_passed

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
