#!/usr/bin/env python3
"""Compare blocked CacheSense-IR Conv2D with CPU PyTorch."""

import argparse
import sys

try:
    import numpy as np
    import torch
    import torch.nn.functional as functional
except ImportError as error:
    raise SystemExit(
        "Missing validation dependency. Install python/requirements.txt."
    ) from error

from cachesense import CacheSenseGEMM


def _validate_fp32(engine, seed):
    generator = np.random.default_rng(seed)
    cases = (
        (
            "1x1, bias",
            (1, 2, 3, 4),
            (3, 2, 1, 1),
            (1, 1),
            (0, 0),
        ),
        (
            "3x2, multi-batch/stride/padding",
            (2, 2, 4, 5),
            (3, 2, 3, 2),
            (2, 1),
            (1, 0),
        ),
    )
    for label, input_shape, weight_shape, stride, padding in cases:
        input_values = generator.standard_normal(input_shape).astype(np.float32)
        weights = generator.standard_normal(weight_shape).astype(np.float32)
        bias = generator.standard_normal((weight_shape[0],)).astype(np.float32)
        expected = functional.conv2d(
            torch.from_numpy(input_values),
            torch.from_numpy(weights),
            torch.from_numpy(bias),
            stride=stride,
            padding=padding,
        ).numpy()
        actual = engine.conv2d_fp32_blocked(
            input_values, weights, bias, stride=stride, padding=padding, tile_size=3
        )
        if actual.shape != expected.shape or not np.allclose(
            actual, expected, rtol=2e-5, atol=2e-5
        ):
            raise AssertionError(f"FP32 Conv2D mismatch for {label}")
        print(f"FP32 {label:<34} PASS (rtol=2e-5, atol=2e-5)")


def _validate_int8(engine, seed):
    generator = np.random.default_rng(seed)
    input_values = generator.choice(
        np.array([-128, -1, 0, 1, 127], dtype=np.int16),
        size=(2, 2, 4, 5),
    ).astype(np.int8)
    weights = generator.choice(
        np.array([-128, -1, 0, 1, 127], dtype=np.int16),
        size=(3, 2, 3, 2),
    ).astype(np.int8)
    bias = np.array([3, -9, 17], dtype=np.int32)
    input_zero_point, weight_zero_point = -7, 5
    actual = engine.conv2d_int8_accumulate_blocked(
        input_values,
        weights,
        bias,
        stride=(2, 1),
        padding=(1, 0),
        tile_size=3,
        input_scale=0.125,
        input_zero_point=input_zero_point,
        weight_scale=0.25,
        weight_zero_point=weight_zero_point,
    )
    expected = functional.conv2d(
        torch.from_numpy(input_values.astype(np.float64) - input_zero_point),
        torch.from_numpy(weights.astype(np.float64) - weight_zero_point),
        torch.from_numpy(bias.astype(np.float64)),
        stride=(2, 1),
        padding=(1, 0),
    ).numpy().astype(np.int32)
    if actual.dtype != np.int32 or not np.array_equal(actual, expected):
        raise AssertionError("INT8 Conv2D differs from exact CPU PyTorch reference")
    print("INT8 asymmetric/boundary/multi-batch PASS (exact INT32)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", help="Path to cachesense_gemm shared library.")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        engine = CacheSenseGEMM(args.library)
        print(f"PyTorch {torch.__version__}; CPU references only; seed={args.seed}")
        _validate_fp32(engine, args.seed)
        _validate_int8(engine, args.seed + 1)
    except (AssertionError, OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"Conv2D validation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
