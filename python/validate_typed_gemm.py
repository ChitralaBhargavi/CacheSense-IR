#!/usr/bin/env python3
"""Validate FP32 and quantized INT8 GEMM against NumPy and CPU PyTorch."""

import argparse
import sys

try:
    import numpy as np
    import torch
except ImportError as error:
    raise SystemExit(
        "Missing validation dependency. Install python/requirements.txt."
    ) from error

from cachesense import CacheSenseGEMM


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _run_fp32(engine: CacheSenseGEMM, seed: int) -> None:
    generator = np.random.default_rng(seed)
    a = generator.standard_normal((17, 23), dtype=np.float32)
    b = generator.standard_normal((23, 11), dtype=np.float32)
    reference_numpy = np.matmul(a, b)
    reference_torch = torch.matmul(torch.from_numpy(a), torch.from_numpy(b)).numpy()
    for label, result in (
        ("FP32 naive", engine.gemm_fp32_naive(a, b)),
        ("FP32 blocked", engine.gemm_fp32_blocked(a, b, 16)),
    ):
        _check(result.dtype == np.float32, f"{label} output dtype")
        _check(
            np.allclose(result, reference_numpy, rtol=2e-5, atol=2e-5),
            f"{label} differs from NumPy FP32 reference",
        )
        _check(
            np.allclose(result, reference_torch, rtol=2e-5, atol=2e-5),
            f"{label} differs from PyTorch FP32 reference",
        )
        print(f"{label:<24} PASS (rtol=2e-5, atol=2e-5)")
    try:
        engine.gemm_fp32_naive(a.astype(np.float64), b.astype(np.float64))
    except TypeError:
        pass
    else:
        raise AssertionError("FP32 wrapper silently accepted FP64 inputs")


def _run_int8(engine: CacheSenseGEMM, seed: int) -> None:
    generator = np.random.default_rng(seed)
    a = generator.integers(-128, 128, size=(9, 21), dtype=np.int8)
    b = generator.integers(-128, 128, size=(21, 7), dtype=np.int8)
    scale_a, zero_a = 0.125, -7
    scale_b, zero_b = 0.25, 3
    expected_numpy = (
        (a.astype(np.int64) - zero_a)
        @ (b.astype(np.int64) - zero_b)
    ).astype(np.int32)
    torch_a = torch.from_numpy(a.astype(np.int32) - zero_a)
    torch_b = torch.from_numpy(b.astype(np.int32) - zero_b)
    expected_torch = torch.matmul(torch_a.to(torch.int64), torch_b.to(torch.int64))
    result = engine.gemm_int8_accumulate(
        a, b, 16, scale_a, zero_a, scale_b, zero_b
    )
    _check(np.array_equal(result, expected_numpy), "INT8 differs from NumPy INT64 reference")
    _check(
        np.array_equal(result.astype(np.int64), expected_torch.numpy()),
        "INT8 differs from PyTorch integer reference",
    )
    _check(result.dtype == np.int32, "INT8 accumulator output is INT32")
    print("INT8 asymmetric accumulation PASS (exact INT32)")
    try:
        engine.gemm_int8_accumulate(a.astype(np.float32), b.astype(np.float32))
    except TypeError:
        pass
    else:
        raise AssertionError("INT8 wrapper silently accepted floating-point inputs")

    boundary_a = np.array([[-128, 127, 0, -1]], dtype=np.int8)
    boundary_b = np.array([[127], [-128], [0], [1]], dtype=np.int8)
    boundary = engine.gemm_int8_accumulate(
        boundary_a, boundary_b, 2, 1.0, -3, 1.0, 5
    )
    boundary_reference = (
        (boundary_a.astype(np.int64) + 3)
        @ (boundary_b.astype(np.int64) - 5)
    ).astype(np.int32)
    _check(np.array_equal(boundary, boundary_reference), "INT8 boundary values")
    print("INT8 signed boundary inputs       PASS")

    accumulator = np.array([[-1000, -1, 1, 1000]], dtype=np.int32)
    requantized = engine.gemm_int8_requantize(
        accumulator, 1.0, 0, 1.0, 0, 2.0, 10
    )
    expected_requantized = np.array([[-128, 9, 11, 127]], dtype=np.int8)
    _check(
        np.array_equal(requantized, expected_requantized),
        "INT8 requantization rounding/saturation boundaries",
    )
    print("INT8 requantization boundaries    PASS (ties away, saturated)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", help="Path to cachesense_gemm shared library.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        engine = CacheSenseGEMM(args.library)
        print(f"PyTorch {torch.__version__}; CPU references only; seed={args.seed}")
        _run_fp32(engine, args.seed)
        _run_int8(engine, args.seed + 1)
    except (AssertionError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Typed GEMM validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
