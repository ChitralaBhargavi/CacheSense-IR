"""Python wrappers for the CacheSense-IR FP64 GEMM C ABI."""

import ctypes
import math
import os
from pathlib import Path
from typing import Optional, Union

import numpy as np


_SUCCESS = 0
_NAIVE = 0
_BLOCKED = 1
_SIMD = 2
_DLL_DIRECTORY_HANDLES = []


def _library_candidates() -> list[Path]:
    project_root = Path(__file__).resolve().parents[1]
    candidates = []

    configured_path = os.environ.get("CACHESENSE_GEMM_LIBRARY")
    if configured_path:
        candidates.append(Path(configured_path).expanduser())

    candidates.extend(
        [
            project_root / "build" / "cachesense_gemm.dll",
            project_root / "build" / "Release" / "cachesense_gemm.dll",
            project_root / "build" / "libcachesense_gemm.so",
            project_root / "build" / "libcachesense_gemm.dylib",
        ]
    )
    return candidates


def _load_library(library_path: Optional[Union[str, os.PathLike]] = None):
    if library_path is None:
        path = next((candidate for candidate in _library_candidates()
                     if candidate.is_file()), None)
        if path is None:
            expected = ", ".join(str(item) for item in _library_candidates())
            raise OSError(
                "CacheSense-IR shared library was not found. Build it with CMake "
                f"or set CACHESENSE_GEMM_LIBRARY. Searched: {expected}"
            )
    else:
        path = Path(library_path).expanduser().resolve()
        if not path.is_file():
            raise OSError(f"CacheSense-IR shared library not found: {path}")

    if hasattr(os, "add_dll_directory") and os.name == "nt":
        directories = [path.parent]
        directories.extend(
            Path(entry) for entry in os.environ.get("PATH", "").split(os.pathsep)
            if entry
        )
        for directory in directories:
            if directory.is_dir():
                _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(str(directory)))

    library = ctypes.CDLL(str(path))
    double_pointer = ctypes.POINTER(ctypes.c_double)
    size_t = ctypes.c_size_t

    library.cachesense_gemm.argtypes = [
        double_pointer,
        double_pointer,
        double_pointer,
        size_t,
        size_t,
        size_t,
        ctypes.c_int,
        size_t,
    ]
    library.cachesense_gemm.restype = ctypes.c_int
    library.cachesense_gemm_last_error.argtypes = []
    library.cachesense_gemm_last_error.restype = ctypes.c_char_p
    float_pointer = ctypes.POINTER(ctypes.c_float)
    int8_pointer = ctypes.POINTER(ctypes.c_int8)
    int32_pointer = ctypes.POINTER(ctypes.c_int32)

    library.cachesense_gemm_fp32_naive.argtypes = [
        float_pointer, float_pointer, float_pointer, size_t, size_t, size_t
    ]
    library.cachesense_gemm_fp32_naive.restype = ctypes.c_int
    library.cachesense_gemm_fp32_blocked.argtypes = [
        float_pointer, float_pointer, float_pointer, size_t, size_t, size_t, size_t
    ]
    library.cachesense_gemm_fp32_blocked.restype = ctypes.c_int
    library.cachesense_gemm_int8_accumulate.argtypes = [
        int8_pointer, int8_pointer, int32_pointer,
        size_t, size_t, size_t, size_t,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    library.cachesense_gemm_int8_accumulate.restype = ctypes.c_int
    library.cachesense_gemm_int8_requantize.argtypes = [
        int32_pointer, int8_pointer, size_t, size_t,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        ctypes.c_double, ctypes.c_int32,
    ]
    library.cachesense_gemm_int8_requantize.restype = ctypes.c_int
    library.cachesense_conv2d_fp32_blocked.argtypes = [
        float_pointer, float_pointer, float_pointer, float_pointer,
        size_t, size_t, size_t, size_t, size_t, size_t, size_t,
        size_t, size_t, size_t, size_t, size_t,
    ]
    library.cachesense_conv2d_fp32_blocked.restype = ctypes.c_int
    library.cachesense_conv2d_int8_accumulate_blocked.argtypes = [
        int8_pointer, int8_pointer, int32_pointer, int32_pointer,
        size_t, size_t, size_t, size_t, size_t, size_t, size_t,
        size_t, size_t, size_t, size_t, size_t,
        ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
    ]
    library.cachesense_conv2d_int8_accumulate_blocked.restype = ctypes.c_int
    return library


class CacheSenseGEMM:
    """Loaded C++ library with strict NumPy typed matrix validation."""

    def __init__(self, library_path: Optional[Union[str, os.PathLike]] = None):
        self._library = _load_library(library_path)

    def _multiply(self, a, b, algorithm: int, block_size: int) -> np.ndarray:
        left = np.asarray(a)
        right = np.asarray(b)

        if left.dtype != np.float64 or right.dtype != np.float64:
            raise TypeError("GEMM inputs must have dtype numpy.float64; no precision conversion is performed.")
        if left.ndim != 2 or right.ndim != 2:
            raise ValueError("GEMM inputs must be two-dimensional matrices.")
        if left.shape[0] == 0 or left.shape[1] == 0 or right.shape[1] == 0:
            raise ValueError("GEMM dimensions must be greater than zero.")
        if left.shape[1] != right.shape[0]:
            raise ValueError(
                f"Incompatible matrix shapes {left.shape} and {right.shape}."
            )
        if algorithm != _NAIVE and block_size <= 0:
            raise ValueError("Block size must be greater than zero.")

        left = np.ascontiguousarray(left)
        right = np.ascontiguousarray(right)
        m, k = left.shape
        _, n = right.shape
        output = np.empty((m, n), dtype=np.float64, order="C")

        status = self._library.cachesense_gemm(
            left.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            right.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            m,
            n,
            k,
            algorithm,
            block_size,
        )
        if status != _SUCCESS:
            raw_error = self._library.cachesense_gemm_last_error()
            message = (
                raw_error.decode("utf-8", errors="replace")
                if raw_error
                else "No error details from C++ library."
            )
            raise RuntimeError(f"C++ GEMM failed with status {status}: {message}")
        return output

    def gemm_naive(self, a, b) -> np.ndarray:
        return self._multiply(a, b, _NAIVE, 0)

    def gemm_blocked(self, a, b, block_size: int = 64) -> np.ndarray:
        return self._multiply(a, b, _BLOCKED, block_size)

    def gemm_simd(self, a, b, block_size: int = 64) -> np.ndarray:
        return self._multiply(a, b, _SIMD, block_size)

    def gemm_fp32_naive(self, a, b) -> np.ndarray:
        return self._multiply_fp32(a, b, None)

    def gemm_fp32_blocked(self, a, b, block_size: int = 64) -> np.ndarray:
        return self._multiply_fp32(a, b, block_size)

    def _multiply_fp32(self, a, b, block_size: Optional[int]) -> np.ndarray:
        left, right = _validate_inputs(a, b, np.float32)
        m, k = left.shape
        _, n = right.shape
        output = np.empty((m, n), dtype=np.float32, order="C")
        pointer = ctypes.POINTER(ctypes.c_float)
        if block_size is None:
            status = self._library.cachesense_gemm_fp32_naive(
                left.ctypes.data_as(pointer),
                right.ctypes.data_as(pointer),
                output.ctypes.data_as(pointer),
                m, n, k,
            )
        else:
            if block_size <= 0:
                raise ValueError("Block size must be greater than zero.")
            status = self._library.cachesense_gemm_fp32_blocked(
                left.ctypes.data_as(pointer),
                right.ctypes.data_as(pointer),
                output.ctypes.data_as(pointer),
                m, n, k, block_size,
            )
        self._raise_for_status(status, "FP32 GEMM")
        return output

    def gemm_int8_accumulate(
        self,
        a,
        b,
        block_size: int = 64,
        scale_a: float = 1.0,
        zero_point_a: int = 0,
        scale_b: float = 1.0,
        zero_point_b: int = 0,
    ) -> np.ndarray:
        left, right = _validate_inputs(a, b, np.int8)
        if block_size <= 0:
            raise ValueError("Block size must be greater than zero.")
        _validate_quantization(scale_a, zero_point_a, "A")
        _validate_quantization(scale_b, zero_point_b, "B")
        m, k = left.shape
        _, n = right.shape
        output = np.empty((m, n), dtype=np.int32, order="C")
        pointer = ctypes.POINTER(ctypes.c_int8)
        status = self._library.cachesense_gemm_int8_accumulate(
            left.ctypes.data_as(pointer),
            right.ctypes.data_as(pointer),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            m, n, k, block_size,
            scale_a, zero_point_a, scale_b, zero_point_b,
        )
        self._raise_for_status(status, "INT8 GEMM")
        return output

    def gemm_int8_requantize(
        self,
        accumulator,
        scale_a: float,
        zero_point_a: int,
        scale_b: float,
        zero_point_b: int,
        output_scale: float,
        output_zero_point: int,
    ) -> np.ndarray:
        values = np.asarray(accumulator)
        if values.dtype != np.int32:
            raise TypeError("Accumulator input must have dtype numpy.int32.")
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("Accumulator must be a non-empty 2D matrix.")
        _validate_quantization(scale_a, zero_point_a, "A")
        _validate_quantization(scale_b, zero_point_b, "B")
        _validate_quantization(output_scale, output_zero_point, "output")
        values = np.ascontiguousarray(values)
        output = np.empty(values.shape, dtype=np.int8, order="C")
        status = self._library.cachesense_gemm_int8_requantize(
            values.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            output.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            values.shape[0], values.shape[1],
            scale_a, zero_point_a, scale_b, zero_point_b,
            output_scale, output_zero_point,
        )
        self._raise_for_status(status, "INT8 requantization")
        return output

    def _raise_for_status(self, status: int, operation: str) -> None:
        if status != _SUCCESS:
            raw_error = self._library.cachesense_gemm_last_error()
            message = (
                raw_error.decode("utf-8", errors="replace")
                if raw_error
                else "No error details from C++ library."
            )
            raise RuntimeError(
                f"C++ {operation} failed with status {status}: {message}"
            )

    def conv2d_fp32_blocked(
        self, input_values, weights, bias=None, stride=(1, 1),
        padding=(0, 0), tile_size: int = 32,
    ) -> np.ndarray:
        input_array, weight_array = _validate_conv2d_inputs(
            input_values, weights, np.float32
        )
        stride_height, stride_width = _positive_pair(stride, "stride")
        padding_height, padding_width = _nonnegative_pair(padding, "padding")
        if tile_size <= 0:
            raise ValueError("Tile size must be greater than zero.")
        bias_array = _validate_conv2d_bias(bias, weight_array.shape[0], np.float32)
        output_shape = _conv2d_output_shape(
            input_array.shape, weight_array.shape, stride, padding
        )
        output = np.empty(output_shape, dtype=np.float32, order="C")
        float_pointer = ctypes.POINTER(ctypes.c_float)
        status = self._library.cachesense_conv2d_fp32_blocked(
            input_array.ctypes.data_as(float_pointer),
            weight_array.ctypes.data_as(float_pointer),
            None if bias_array is None else bias_array.ctypes.data_as(float_pointer),
            output.ctypes.data_as(float_pointer),
            *input_array.shape,
            weight_array.shape[0],
            weight_array.shape[2],
            weight_array.shape[3],
            stride_height,
            stride_width,
            padding_height,
            padding_width,
            tile_size,
        )
        self._raise_for_status(status, "FP32 Conv2D")
        return output

    def conv2d_int8_accumulate_blocked(
        self, input_values, weights, bias=None, stride=(1, 1),
        padding=(0, 0), tile_size: int = 32,
        input_scale: float = 1.0, input_zero_point: int = 0,
        weight_scale: float = 1.0, weight_zero_point: int = 0,
    ) -> np.ndarray:
        input_array, weight_array = _validate_conv2d_inputs(
            input_values, weights, np.int8
        )
        stride_height, stride_width = _positive_pair(stride, "stride")
        padding_height, padding_width = _nonnegative_pair(padding, "padding")
        if tile_size <= 0:
            raise ValueError("Tile size must be greater than zero.")
        bias_array = _validate_conv2d_bias(bias, weight_array.shape[0], np.int32)
        _validate_quantization(input_scale, input_zero_point, "input")
        _validate_quantization(weight_scale, weight_zero_point, "weight")
        output_shape = _conv2d_output_shape(
            input_array.shape, weight_array.shape, stride, padding
        )
        output = np.empty(output_shape, dtype=np.int32, order="C")
        int8_pointer = ctypes.POINTER(ctypes.c_int8)
        int32_pointer = ctypes.POINTER(ctypes.c_int32)
        status = self._library.cachesense_conv2d_int8_accumulate_blocked(
            input_array.ctypes.data_as(int8_pointer),
            weight_array.ctypes.data_as(int8_pointer),
            None if bias_array is None else bias_array.ctypes.data_as(int32_pointer),
            output.ctypes.data_as(int32_pointer),
            *input_array.shape,
            weight_array.shape[0],
            weight_array.shape[2],
            weight_array.shape[3],
            stride_height,
            stride_width,
            padding_height,
            padding_width,
            tile_size,
            input_scale,
            input_zero_point,
            weight_scale,
            weight_zero_point,
        )
        self._raise_for_status(status, "INT8 Conv2D")
        return output


_default_instance = None


def _validate_inputs(a, b, dtype):
    left = np.asarray(a)
    right = np.asarray(b)
    if left.dtype != dtype or right.dtype != dtype:
        raise TypeError(
            f"GEMM inputs must both have dtype {dtype}; no conversion is performed."
        )
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("GEMM inputs must be two-dimensional matrices.")
    if left.shape[0] == 0 or left.shape[1] == 0 or right.shape[1] == 0:
        raise ValueError("GEMM dimensions must be greater than zero.")
    if left.shape[1] != right.shape[0]:
        raise ValueError(
            f"Incompatible matrix shapes {left.shape} and {right.shape}."
        )
    return np.ascontiguousarray(left), np.ascontiguousarray(right)


def _validate_quantization(scale, zero_point, name):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name} scale must be finite and positive.")
    if not isinstance(zero_point, int) or not -128 <= zero_point <= 127:
        raise ValueError(f"{name} zero point must be an integer in [-128, 127].")


def _validate_conv2d_inputs(input_values, weights, dtype):
    input_array = np.asarray(input_values)
    weight_array = np.asarray(weights)
    if input_array.dtype != dtype or weight_array.dtype != dtype:
        raise TypeError(
            f"Conv2D inputs and weights must both have dtype {dtype}; "
            "no conversion is performed."
        )
    if input_array.ndim != 4 or weight_array.ndim != 4:
        raise ValueError("Conv2D input and weights must be NCHW and OIHW rank-4 arrays.")
    if any(dimension <= 0 for dimension in input_array.shape + weight_array.shape):
        raise ValueError("Conv2D dimensions must all be greater than zero.")
    if input_array.shape[1] != weight_array.shape[1]:
        raise ValueError("Conv2D input and weight channels do not match.")
    return np.ascontiguousarray(input_array), np.ascontiguousarray(weight_array)


def _validate_conv2d_bias(bias, output_channels, dtype):
    if bias is None:
        return None
    values = np.asarray(bias)
    if values.dtype != dtype or values.shape != (output_channels,):
        raise TypeError(
            f"Conv2D bias must be a {dtype} vector of length {output_channels}."
        )
    return np.ascontiguousarray(values)


def _positive_pair(value, name):
    if len(value) != 2 or any(not isinstance(item, int) or item <= 0 for item in value):
        raise ValueError(f"{name} must contain two positive integers.")
    return value


def _nonnegative_pair(value, name):
    if len(value) != 2 or any(not isinstance(item, int) or item < 0 for item in value):
        raise ValueError(f"{name} must contain two non-negative integers.")
    return value


def _conv2d_output_shape(input_shape, weight_shape, stride, padding):
    stride_height, stride_width = _positive_pair(stride, "stride")
    padding_height, padding_width = _nonnegative_pair(padding, "padding")
    batch, _, input_height, input_width = input_shape
    output_channels, _, kernel_height, kernel_width = weight_shape
    padded_height = input_height + 2 * padding_height
    padded_width = input_width + 2 * padding_width
    if kernel_height > padded_height or kernel_width > padded_width:
        raise ValueError("Conv2D kernel exceeds padded input dimensions.")
    return (
        batch,
        output_channels,
        (padded_height - kernel_height) // stride_height + 1,
        (padded_width - kernel_width) // stride_width + 1,
    )


def _default() -> CacheSenseGEMM:
    global _default_instance
    if _default_instance is None:
        _default_instance = CacheSenseGEMM()
    return _default_instance


def gemm_naive(a, b) -> np.ndarray:
    return _default().gemm_naive(a, b)


def gemm_blocked(a, b, block_size: int = 64) -> np.ndarray:
    return _default().gemm_blocked(a, b, block_size)


def gemm_simd(a, b, block_size: int = 64) -> np.ndarray:
    return _default().gemm_simd(a, b, block_size)
