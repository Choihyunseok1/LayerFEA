"""Rapid startup for uniform-height layered HEX8 meshes, using double-precision PCG."""

import ctypes as c
import os
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import linalg

from fem import solid_k, stiffness
from multilevel import BITS, ORDER, coarse_fixed, encode, make_bricks, parent, transfer

BACKEND = "CUDA · PCG"


def levels(m, mat, fixed):
    """Form the exact element templates and an additive multilevel preconditioner.

    Only the search direction uses a continuous trilinear hierarchy. The matrix
    action and final equilibrium always retain both faces of every printed bond.
    """
    n = len(m["t"])
    if (
        not n
        or m["t"].shape != (n, 8)
        or m["grid"].shape != (n, 3)
        or m["frac"].shape != (n, 8)
        or m["h"].shape != (n,)
        or m["bond"].shape != (len(m["area"]), 2)
        or m["area"].ndim != 1
        or fixed.shape != (len(m["p"]),)
        or fixed.dtype != np.bool_
        or any(m[name].dtype.kind not in "iu" for name in ("t", "grid", "bond"))
        or m["t"].min() < 0
        or m["t"].max() >= len(fixed)
        or not np.isfinite(m["area"]).all()
        or np.any(m["area"] <= 0)
    ):
        raise ValueError("Invalid layered mesh data")
    if np.ptp(m["h"]) != 0 or np.ptp(m["grid"], axis=0).max() >= 2**20 - 1:
        raise ValueError("Unsupported grid for the uniform-height solver")
    keys = encode(*(m["grid"] - m["grid"].min(0)).T)
    cells = np.ascontiguousarray(m["t"][:, ORDER], dtype=np.int32)
    if len(np.unique(keys)) != len(cells):
        raise ValueError("Invalid element connectivity")
    size = [*m["size"], m["h"][0]]
    uni, inv = np.unique(m["frac"], axis=0, return_inverse=True)
    inv = inv.ravel().astype("i")
    if len(uni) > 20000:
        raise ValueError("Too many distinct extrusion templates")
    ke = (
        (uni @ solid_k(size, stiffness(mat)).reshape(8, -1))
        .reshape(-1, 8, 3, 8, 3)[:, ORDER][:, :, :, ORDER]
        .reshape(-1, 24, 24)
    )
    diag = np.zeros((len(m["p"]), 3))
    d = np.diagonal(ke, axis1=1, axis2=2).reshape(-1, 8, 3)
    for i in range(8):
        diag[cells[:, i]] += d[inv, i]
    # inverse for paired face degrees of freedom
    if not np.isfinite(diag).all() or np.any(diag <= 0):
        raise ValueError("Invalid rigidities")
    own = 1 / diag
    own[fixed] = 0
    shared = np.zeros_like(own)
    nbr = np.arange(len(own), dtype="i4")
    a, b = m["bond"].T
    if a.size and (
        m["bond"].min() < 0
        or m["bond"].max() >= len(fixed)
        or np.unique(m["bond"]).size != 2 * len(a)
    ):
        raise ValueError("A contact node must have at most one mate")
    k = np.ascontiguousarray(
        m["area"][:, None] * [mat.kt, mat.kt, mat.kn], dtype=np.float64
    )
    den = 1 + k * (own[a] + own[b])
    shared[a] = shared[b] = k * own[a] * own[b] / den
    own[a], own[b] = own[a] * (1 + k * own[b]) / den, own[b] * (1 + k * own[a]) / den
    nbr[a], nbr[b] = b, a
    yield cells, ke, inv, own, shared, nbr, k
    P = np.stack(
        [
            np.kron(
                np.prod(
                    1 - np.abs((BITS[:, None] + corner) * 0.5 - BITS[None, :]), axis=2
                ),
                np.eye(3),
            )
            for corner in BITS
        ]
    )
    for lev in range(10):
        pk, group, off = parent(keys)
        group = group.ravel()
        grid, ncell = make_bricks(pk)
        ids = transfer(cells, group, off, len(fixed), False)
        nf = coarse_fixed(ids, ncell, fixed, len(grid), False).astype(bool)
        w = np.zeros((len(pk), 24, 24))
        for i in range(8):
            sel = off == i
            subset = ke[inv[sel]] if not lev else ke[sel]
            w[group[sel]] += P[i].T @ subset @ P[i]
        diag = np.zeros((len(grid), 3))
        for i in range(8):
            diag[ncell[:, i]] += np.diagonal(w, axis1=1, axis2=2)[:, 3 * i : 3 * i + 3]
        weight = 1 / diag
        weight[nf] = 0
        last = len(grid) <= 500
        if not last and lev == 9:
            raise ValueError("Coarse operator would be too large")
        rhs = None
        if last:
            ii = (ncell[:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
            dense = np.zeros((weight.size, weight.size))
            for i in range(24):
                np.add.at(dense, (ii[:, i, None], ii), w[:, i])
            mask = ~nf.repeat(3)
            A = dense[np.ix_(mask, mask)]
            # Regularization is local to the preconditioner, never the physical system.
            if len(A):
                A.flat[:: len(A) + 1] += max(A.diagonal()) * 1e-10
            rhs = np.zeros_like(dense)
            if len(A):
                rhs[np.ix_(mask, mask)] = linalg.cho_solve(
                    linalg.cho_factor(A, check_finite=False),
                    np.eye(len(A)),
                    check_finite=False,
                )
        ids[fixed] = -1
        yield ids, ncell, weight, rhs
        if last:
            return
        fixed, keys, cells, ke = nf, pk, ncell, w


@lru_cache(maxsize=1)
def compile_native():
    # Resolve only the CUDA toolkit in LayerFEA's venv.
    folder = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cuda_nvrtc/bin"

    def call(fn, *args):
        status = fn(*args)
        if status:
            raise RuntimeError(f"{fn.__name__} failed with status {status}")

    drv = c.WinDLL("nvcuda.dll", winmode=0x800)
    call(drv.cuInit, 0)
    device = c.c_int()
    call(drv.cuDeviceGet, c.byref(device), 0)
    major, minor = c.c_int(), c.c_int()
    call(drv.cuDeviceComputeCapability, c.byref(major), c.byref(minor), device)
    arch = f"--gpu-architecture=sm_{major.value}{minor.value}"
    with os.add_dll_directory(str(folder)):
        library = next(folder.glob("nvrtc64_*_0.dll"), None)
        if library is None:
            raise ImportError("NVRTC not installed")
        rt = c.WinDLL(str(library))
        kernel = Path(__file__).with_name("bpx.cu").read_bytes()
        prog = c.c_void_p()
        call(rt.nvrtcCreateProgram, c.byref(prog), kernel, b"bpx.cu", 0, None, None)
        try:
            opts = (c.c_char_p * 2)(arch.encode(), b"--std=c++14")
            call(rt.nvrtcCompileProgram, prog, len(opts), opts)
            size = c.c_size_t()
            call(rt.nvrtcGetCUBINSize, prog, c.byref(size))
            blob = c.create_string_buffer(size.value)
            call(rt.nvrtcGetCUBIN, prog, blob)
            return blob.raw
        finally:
            rt.nvrtcDestroyProgram(c.byref(prog))


def program(cubin):
    from finesolve import cuda

    cp = cuda()
    stream = cp.cuda.Stream(non_blocking=True)
    mod = cp.cuda.function.Module()
    mod.load(cubin.result())
    return (
        cp,
        stream,
        {
            k: mod.get_function(k)
            for k in [
                "act",
                "join",
                "dot",
                "diag",
                "transfer",
                "dense",
                "direction",
                "update",
            ]
        },
    )


class PCG:
    def __init__(self, m, mat, fixed):
        # CUDA import, compilation and the CPU hierarchy are independent.
        with ThreadPoolExecutor(2) as pool:
            f = pool.submit(program, pool.submit(compile_native))
            ops = list(levels(m, mat, fixed))
            cp, self.stream, self.fn = f.result()
        self.cp = cp
        self.n = 3 * len(fixed)
        self.fixed = fixed
        with self.stream:
            cells, K, typ, own, pair, mate, k = ops[0]
            self.element = [
                len(cells) * 32,
                np.int32(len(cells)),
                *[cp.asarray(np.ascontiguousarray(a)) for a in (cells, typ, K)],
            ]
            self.bond = [
                k.size,
                np.int32(k.size),
                cp.asarray(np.ascontiguousarray(m["bond"], dtype=np.int32)),
                cp.asarray(k),
            ]
            self.inv = [cp.asarray(np.ascontiguousarray(a)) for a in (own, pair, mate)]
            self.r, self.x, self.p, self.ap, self.z = [
                cp.zeros(self.n, cp.float64) for _ in range(5)
            ]
            self.old, self.new, self.den = [cp.zeros(1, cp.float64) for _ in range(3)]
            self.data = []
            r, z = self.r, self.z
            for ids, coarse, w, A in ops[1:]:
                b, u = cp.empty(w.size, "d"), cp.empty(w.size, "d")
                self.data.append(
                    (
                        len(ids),
                        np.int32(len(ids)),
                        cp.asarray(ids),
                        cp.asarray(np.ascontiguousarray(coarse)),
                        cp.asarray(w),
                        r,
                        b,
                        z,
                        u,
                    )
                )
                r, z = b, u
            self.bottom = (A.shape[0] * 32, np.int32(A.shape[0]), cp.asarray(A), r, z)
            self.step()
            self.stream.synchronize()
            # Record four steps (an even number preserves the two dot-product slots).
            self.stream.begin_capture()
            for _ in range(4):
                self.step()
            self.graph = self.stream.end_capture()
            self.graph.launch(self.stream)
            self.stream.synchronize()

    def run(self, k, n, *args):
        self.fn[k](((n + 127) // 128,), (128,), args)

    def apply(self, p, y):
        y.fill(0)
        self.run("act", *self.element, p, y)
        if self.bond[0]:
            self.run("join", *self.bond, p, y)

    def step(self):
        z = self.z
        n = np.int32(self.n)
        self.run("diag", self.n, n, self.r, z, *self.inv)
        for a in self.data:
            a[6].fill(0)
            a[8].fill(0)
            self.run("transfer", *a, np.int32(1), np.int32(0))
        self.run("dense", *self.bottom)
        for i, a in enumerate(reversed(self.data)):
            self.run("transfer", *a, np.int32(0), np.int32(i == 0))
        self.new.fill(0)
        self.den.fill(0)
        self.run("dot", self.n, n, self.r, self.z, self.new)
        self.run("direction", self.n, n, self.z, self.p, self.new, self.old)
        self.apply(self.p, self.ap)
        self.run("dot", self.n, n, self.p, self.ap, self.den)
        self.run(
            "update",
            self.n,
            n,
            self.p,
            self.ap,
            self.r,
            self.x,
            self.new,
            self.den,
            self.inv[0],
        )
        self.old, self.new = self.new, self.old

    def action(self, unit):
        if np.shape(unit) != (self.n,):
            raise ValueError("Invalid displacement vector")
        with self.stream:
            self.x.set(np.ascontiguousarray(unit, dtype=np.float64))
            self.apply(self.x, self.ap)
            return self.ap.get()

    def solve(self, b):
        b = np.ascontiguousarray(b, dtype=np.float64)
        norm = np.linalg.norm(b)
        if b.shape != (self.n,) or not np.isfinite(norm) or norm <= 0:
            raise ValueError("Invalid right-hand side")
        with self.stream:
            self.r.set(b)
            self.x.fill(0)
            self.p.fill(0)
            self.old.fill(0)
            self.new.fill(0)
            for _ in range(48):
                for _ in range(8):
                    self.graph.launch(self.stream)
                if np.linalg.norm(self.r.get()) < 1e-10 * norm:
                    break
            # Re-apply the true full operator. The recursive residual alone can drift.
            self.apply(self.x, self.ap)
            response = self.ap.get()
            residual = (response - b).reshape(-1, 3)
            err = np.linalg.norm(residual[~self.fixed]) / norm
            balance = np.linalg.norm(
                residual[self.fixed].sum(0) + b.reshape(-1, 3).sum(0)
            )
            if not np.isfinite(err + balance) or err > 1.0e-8 or balance > 1.0e-7:
                raise ArithmeticError(
                    "PCG did not converge to the required equilibrium"
                )
            return self.x.get(), response


def quick_solver(m, mat, free):
    if (
        sys.platform != "win32"
        or free.sum() < 100000
        or "grid" not in m
        or np.ptp(m["h"]) != 0
    ):
        return None
    try:
        return PCG(m, mat, ~free[::3])
    except (
        OSError,
        ImportError,
        AttributeError,
        TypeError,
        ValueError,
        RuntimeError,
        MemoryError,
        ArithmeticError,
    ):
        # Missing compiler, unsupported device, or unsuitable hierarchy: use direct FE.
        return None
