"""Differentially validate the C++ GEMM variants against PyTorch FP64."""

import argparse
import ctypes
import sys

import numpy as np
import torch

from cachesense import CacheSenseGEMM


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", help="Path to the CacheSense-IR shared library.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--block-size", type=int, default=64)
    return parser.parse_args()


def test_case(
    engine: CacheSenseGEMM,
    name: str,
    m: int,
    n: int,
    k: int,
    seed: int,
    atol: float,
    rtol: float,
    block_size: int,
) -> bool:
    generator = np.random.default_rng(seed)
    a = generator.standard_normal((m, k)).astype(np.float64, copy=False)
    b = generator.standard_normal((k, n)).astype(np.float64, copy=False)
    reference = torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()

    implementations = (
        ("Naive", engine.gemm_naive),
        ("Blocked", lambda left, right: engine.gemm_blocked(left, right, block_size)),
        ("SIMD", lambda left, right: engine.gemm_simd(left, right, block_size)),
    )
    all_passed = True

    for label, implementation in implementations:
        try:
            result = implementation(a, b)
            differences = np.abs(result - reference)
            max_error = float(np.max(differences))
            mean_error = float(np.mean(differences))
            passed = bool(np.allclose(result, reference, atol=atol, rtol=rtol))
            detail = f"max_abs={max_error:.3e}, mean_abs={mean_error:.3e}"
        except (RuntimeError, ValueError, TypeError) as error:
            passed = False
            detail = str(error)

        print(f"{name:<25} {label:<10} {'PASS' if passed else 'FAIL':<5} {detail}")
        all_passed = all_passed and passed

    return all_passed


def main() -> int:
    args = parse_arguments()
    if args.atol < 0 or args.rtol < 0 or args.block_size <= 0:
        print("Tolerances must be non-negative and block size must be positive.", file=sys.stderr)
        return 2

    try:
        engine = CacheSenseGEMM(args.library)
    except OSError as error:
        print(f"Unable to initialize CacheSense-IR: {error}", file=sys.stderr)
        return 2

    print(f"PyTorch {torch.__version__}; reference dtype: float64")
    print(f"Tolerance: atol={args.atol:g}, rtol={args.rtol:g}; seed={args.seed}")
    print(f"{'Test':<25} {'Implementation':<10} {'Result':<5} Error metrics")

    cases = (
        ("square 4x4", 4, 4, 4),
        ("square 16x16", 16, 16, 16),
        ("square 64x64", 64, 64, 64),
        ("square 128x128", 128, 128, 128),
        ("rectangular 19x23x37", 19, 37, 23),
        ("rectangular 127x131x65", 127, 65, 131),
    )
    all_passed = True
    for index, (name, m, n, k) in enumerate(cases):
        all_passed = test_case(
            engine,
            name,
            m,
            n,
            k,
            args.seed + index,
            args.atol,
            args.rtol,
            args.block_size,
        ) and all_passed

    invalid_cases_passed = True
    matrix = np.ones((1, 1), dtype=np.float64)
    try:
        engine.gemm_naive(matrix, np.ones((2, 1), dtype=np.float64))
        invalid_cases_passed = False
        invalid_message = "incompatible shapes were not rejected"
    except ValueError:
        invalid_message = "incompatible shapes rejected"
    print(
        f"{'invalid dimensions':<25} {'Python API':<10} "
        f"{'PASS' if invalid_cases_passed else 'FAIL':<5} {invalid_message}"
    )

    one = np.ones(1, dtype=np.float64)
    zero_dimension_status = engine._library.cachesense_gemm(
        one.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        one.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        one.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        0,
        1,
        1,
        0,
        0,
    )
    zero_dimension_passed = zero_dimension_status == 1
    print(
        f"{'zero C ABI dimension':<25} {'C API':<10} "
        f"{'PASS' if zero_dimension_passed else 'FAIL':<5} "
        f"{'rejected safely' if zero_dimension_passed else 'was not rejected'}"
    )

    pointer_status = engine._library.cachesense_gemm(
        None,
        None,
        None,
        1,
        1,
        1,
        0,
        0,
    )
    pointer_error = engine._library.cachesense_gemm_last_error()
    invalid_pointers_passed = (
        pointer_status == 1 and pointer_error is not None
    )
    pointer_message = (
        "null pointers rejected"
        if invalid_pointers_passed
        else f"unexpected status {pointer_status}"
    )

    print(
        f"{'null pointers':<25} {'C API':<10} "
        f"{'PASS' if invalid_pointers_passed else 'FAIL':<5} {pointer_message}"
    )

    try:
        engine.gemm_naive(
            np.ones((2, 2), dtype=np.float32),
            np.ones((2, 2), dtype=np.float64),
        )
        fp32_rejected = False
        fp32_message = "FP32 input was accepted"
    except TypeError:
        fp32_rejected = True
        fp32_message = "FP32 input rejected without conversion"
    print(
        f"{'FP32 input':<25} {'Python API':<10} "
        f"{'PASS' if fp32_rejected else 'FAIL':<5} {fp32_message}"
    )

    return 0 if (
        all_passed
        and invalid_cases_passed
        and zero_dimension_passed
        and invalid_pointers_passed
        and fp32_rejected
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
