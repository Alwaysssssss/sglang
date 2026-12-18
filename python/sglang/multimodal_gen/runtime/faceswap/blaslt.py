# SPDX-License-Identifier: Apache-2.0
"""Minimal CUDA 12 cuBLASLt binding for bias-free H3 BF16 projections."""

import ctypes as ct

import torch

# Q/K/V, attention output, FFN up and FFN down, in (K, N) order.
PROJECTIONS = ((5376, 7168), (7168, 5376), (5376, 28672), (14336, 5376))

_P = ct.c_void_p
_I = ct.c_int
_S = ct.c_size_t
_U = ct.c_uint64
_REF = ct.byref
_CUDA_R_16BF = 14
_CUDA_R_32F = 0
_COMPUTE_32F = 68
_DESC_TRANSA = 3
_OP_T = 1


class _Heuristic(ct.Structure):
    # CUDA 12 cublasLtMatmulHeuristicResult_t. Only the library writes the
    # opaque algorithm. Never deserialize a device pointer or an algorithm.
    _fields_ = [
        ("algo", _U * 8),
        ("workspace", _S),
        ("status", _I),
        ("waves", ct.c_float),
        ("reserved", _I * 4),
    ]


class LtError(RuntimeError):
    pass


def _check(code):
    if code:
        raise LtError(f"cuBLASLt failed with status {code}")


class BlasLt:
    def __init__(self, stack):
        lib = ct.CDLL("libcublasLt.so.12")
        lib.cublasLtGetVersion.restype = _S
        self.version = lib.cublasLtGetVersion()
        if not 120000 <= self.version < 130000:
            raise LtError(f"Unexpected CUDA 12 cuBLASLt version {self.version}")
        self.stack = stack
        self.lib = lib
        self.handle = self.create("")
        self.alpha, self.beta = ct.c_float(1), ct.c_float(0)

    def create(self, name, *args):
        ptr = _P()
        _check(getattr(self.lib, f"cublasLt{name}Create")(_REF(ptr), *args))
        self.stack.callback(getattr(self.lib, f"cublasLt{name}Destroy"), ptr)
        return ptr

    def config(self, candidate):
        # ID, tile, split-K, reduction, CTA swizzling, custom option, stages,
        # inner shape and cluster shape, as defined by CUDA 12 cublasLt.h.
        values = []
        for attr in range(9):
            value = ct.c_uint16() if attr >= 7 else _I()
            _check(
                self.lib.cublasLtMatmulAlgoConfigGetAttribute(
                    _REF(candidate.algo),
                    _I(attr),
                    _REF(value),
                    _S(ct.sizeof(value)),
                    None,
                )
            )
            values.append(value.value)
        return tuple(values)


class Projection:
    """Row-major X[M,K] @ W[K,N] with a column-major, transposed weight."""

    def __init__(self, lt, shape):
        self.lt = lt
        self.shape = shape
        m, k, n = shape
        self.device = torch.cuda.current_device()
        self.desc = lt.create("MatmulDesc", _I(_COMPUTE_32F), _I(_CUDA_R_32F))
        transpose = _I(_OP_T)
        _check(
            lt.lib.cublasLtMatmulDescSetAttribute(
                self.desc, _I(_DESC_TRANSA), _REF(transpose), _S(ct.sizeof(transpose))
            )
        )

        def layout(rows, cols):
            return lt.create(
                "MatrixLayout", _I(_CUDA_R_16BF), _U(rows), _U(cols), ct.c_int64(rows)
            )

        # Compute Y^T = W^T X^T. No tensor is transposed or copied here.
        self.a = layout(k, n)
        self.b = layout(k, m)
        self.c = layout(n, m)

    def candidates(self, count=16):
        lt = self.lt
        preference = lt.create("MatmulPreference")
        results = (_Heuristic * count)()
        returned = _I()
        _check(
            lt.lib.cublasLtMatmulAlgoGetHeuristic(
                lt.handle,
                self.desc,
                self.a,
                self.b,
                self.c,
                self.c,
                preference,
                _I(count),
                results,
                _REF(returned),
            )
        )
        candidates = {}
        for i in range(returned.value):
            item = results[i]
            if item.status or item.workspace:
                continue
            key = lt.config(item)
            if key[2] in (0, 1) and key[3] == 0:
                candidates[key] = item
        return candidates

    def supports(self, x, weight):
        m, k, n = self.shape
        return (
            x.device.index == self.device
            and x.is_cuda
            and weight.device == x.device
            and torch.cuda.current_device() == self.device
            and x.dtype == weight.dtype == torch.bfloat16
            and x.shape == (m, k)
            and weight.shape == (k, n)
            and x.is_contiguous()
            and weight.stride() == (1, k)
            and x.data_ptr() % 256 == weight.data_ptr() % 256 == 0
        )

    def run(self, candidate, x, weight, out):
        m, _, n = self.shape
        if not (
            self.supports(x, weight)
            and out.shape == (m, n)
            and out.dtype == x.dtype
            and out.device == x.device
            and out.is_contiguous()
            and out.data_ptr() % 256 == 0
        ):
            raise LtError("Unexpected BF16 projection layout")
        lt = self.lt
        stream = torch.cuda.current_stream()
        _check(
            lt.lib.cublasLtMatmul(
                lt.handle,
                self.desc,
                _REF(lt.alpha),
                _P(weight.data_ptr()),
                self.a,
                _P(x.data_ptr()),
                self.b,
                _REF(lt.beta),
                _P(out.data_ptr()),
                self.c,
                _P(out.data_ptr()),
                self.c,
                _REF(candidate.algo),
                None,
                _S(0),
                _P(stream.cuda_stream),
            )
        )
        return out


def shape_key(shape):
    return "x".join(map(str, shape))


def environment(lt):
    return {
        "device": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch": str(torch.__version__),
        "cublaslt": lt.version,
        "reduced_bf16": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
    }
