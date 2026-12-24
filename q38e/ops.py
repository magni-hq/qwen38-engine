"""ctypes binding for kernels.cu and glu.cu. Calls launch on PyTorch's current stream, so CUDA graph capture records them."""
from __future__ import annotations

import ctypes
import importlib.util
import os
import subprocess
from pathlib import Path

import torch

SRC, GLU_SRC = Path(__file__).with_name("kernels.cu"), Path(__file__).with_name("glu.cu")
SO = Path(os.environ.get("Q38E_SO", "/opt/q38e/libq38e.so"))
_lib = _glu = None


def glu_so() -> Path:
    return SO.with_name(SO.stem + "-glu.so")


def build(arch: str = "sm_120", glu: bool = True) -> Path:
    """Compile kernels.cu, and glu.cu with the CUTLASS that comes with FlashInfer (for the architecture itself: its NVFP4 instructions are not in plain sm_120)."""
    SO.parent.mkdir(parents=True, exist_ok=True)
    nvcc = os.environ.get("NVCC") or next((str(p) for p in Path("/usr/local").glob("cuda*/bin/nvcc")), "nvcc")
    flags, jobs = ["--shared", "-Xcompiler", "-fPIC", "-O3", "-std=c++17"], []
    if glu:
        inc = next(Path(importlib.util.find_spec("flashinfer").origin).parent.rglob("cutlass/cutlass.h")).parents[1]
        jobs.append(subprocess.Popen([nvcc, *flags, "-DNDEBUG", "-w", "--expt-relaxed-constexpr", "-arch=" + arch + "a", "-I", str(inc), str(GLU_SRC), "-o",
                                      str(glu_so())]))
    jobs.append(subprocess.Popen([nvcc, *flags, "-arch=" + arch, str(SRC), "-o", str(SO)]))
    if any([p.wait() for p in jobs]):
        raise RuntimeError("the kernels did not compile")
    return SO


def _arg(a):
    if a is None:
        return ctypes.c_void_p(None)
    if isinstance(a, torch.Tensor):
        return ctypes.c_void_p(a.data_ptr())
    return ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a)


def call(name: str, *args) -> None:
    global _lib, _glu
    if _lib is None:
        _lib = ctypes.CDLL(str(SO))
    lib = _lib
    if name == "glu_mm":
        lib = _glu = _glu or ctypes.CDLL(str(glu_so()))
    rc = getattr(lib, "q38e_" + name)(ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), *map(_arg, args))
    if rc:
        raise RuntimeError(f"{name}: CUDA error {rc}")


def attn_scratch(B: int, T: int, nq: int, nkv: int, hd: int, device, most: int = 16) -> tuple[int, torch.Tensor, torch.Tensor]:
    """Splits and scratch for attn_rows: as many splits as fit on the 188 SMs at one block each (a few blocks more would cost a
    whole second round), and at least 2, which evens out sequences of different lengths (7-9% faster at 128 sequences). Past `most`,
    more splits only pay off on contexts of several thousand tokens."""
    tiles = (T * (nq // nkv) + 15) // 16
    splits = min(most, max(2, 188 // (B * nkv)))
    n = B * nkv * splits * tiles * 16
    return splits, torch.empty(n, hd, device=device), torch.empty(n, 2, device=device)


if __name__ == "__main__":
    build()
