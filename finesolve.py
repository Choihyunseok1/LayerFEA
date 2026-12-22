"""GPU matrix-free preconditioned conjugate gradients. Double precision defect checks."""

import json, time, sys, os
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from multilevel import PACK
from gpuops import code
from layerfea import atomic

_handles = []


def cuda():
    # CUDA wheels on Windows place NVRTC and its builtins in separate DLL directories.
    if os.name == "nt" and not _handles:
        import ctypes, sysconfig

        root = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
        bins = [p.resolve() for p in root.glob("*/bin") if p.is_dir()]
        if bins:
            os.environ["PATH"] = os.pathsep.join([str(q) for q in bins] + [os.environ["PATH"]])
            if (root / "cuda_runtime" / "include").exists():
                os.environ.setdefault("CUDA_PATH", str(root / "cuda_runtime"))
            _handles.extend(os.add_dll_directory(str(q)) for q in bins)
            _handles.extend(ctypes.WinDLL(str(q)) for q in root.glob("*/bin/nvrtc-builtins*.dll"))
    import cupy

    return cupy


def load(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def bottom(root, lev, G):
    p = root / str(lev)
    ids = np.load(p / "cells.npy")
    fixed = np.load(p / "fixed.npy")
    n = 3 * fixed.size
    raw = np.load(p / "K.npy")
    e = np.empty((len(ids), 18, 18))
    e[:, PACK[0], PACK[1]] = raw
    e[:, PACK[1], PACK[0]] = raw
    ke = G.T @ e @ G / 4**lev
    dof = (3 * ids[:, :, None] + np.arange(3)).reshape(-1, 24)
    mat = coo_matrix(
        (ke.ravel(), (np.repeat(dof, 24, axis=1).ravel(), np.tile(dof, (1, 24)).ravel())),
        shape=(n, n),
    ).tocsr()
    free = np.flatnonzero(~np.repeat(fixed.astype(bool).ravel(), 3))
    A = mat[free][:, free].tocsc()
    factor = splu(A, permc_spec="MMD_AT_PLUS_A")

    def apply(rhs):
        x = np.zeros(n, dtype="f")
        x[free] = factor.solve(rhs[free].astype("d"))
        return x

    return apply


def run(kernel, n, *args):
    kernel(((n + 127) // 128,), (128,), (np.int32(n),) + args)


class System:
    def __init__(self, folder):
        cp = cuda()
        self.cp = cp
        self.folder = folder = Path(folder)
        self.info = info = load(folder / "grid.json")
        root = folder / "mg"
        self.desc = d = load(root / "description.json")
        if info["source"]["sha256"] != d["source"] or load(folder / "cases.json") != d["bc"]:
            raise ValueError("Rebuild hierarchy for these inputs")
        self.kn = d["material"]["kn"]
        self.kt = d["material"]["kt"]
        G, H = (np.load(root / (a + ".npy")) for a in ("G", "H"))
        self.kernels = []
        for double in (False, True):
            mod = cp.RawModule(code=code(G, H, info["sub"] ** 2, double), options=("--std=c++14",))
            names = ["brick", "spring", "clamp"] + (
                [] if double else ["aux", "inverse", "interpolate", "pairdot"]
            )
            self.kernels.append({s: mod.get_function(s) for s in names})
        self.coarse = bottom(root, len(d["levels"]) - 1, G)
        self.data = []

        def read(p):
            return np.load(p)

        self.area = cp.asarray(read(root / "areas.npy"))
        links = read(root / "links.npy")
        self.link = cp.asarray(links)
        nxt = np.full(len(links), -1, "i4")
        valid = np.flatnonzero(links >= 0)
        nxt[links[valid]] = valid
        self.nxt = cp.asarray(nxt)
        del nxt, valid
        for i, (ne, n) in enumerate(d["levels"]):
            p = root / str(i)
            arrays = dict(
                ne=ne,
                n=n,
                fix=cp.asarray(read(p / "fixed.npy")).ravel(),
                cells=cp.asarray(read(p / "cells.npy")),
                x=cp.empty(n * 3, "f"),
            )
            self.data.append(arrays)
            if i:
                arrays["b"] = cp.empty(n * 3, "f")
            if i == len(d["levels"]) - 1:
                break
            arrays["tmp"] = cp.empty(n * 3, "f")
            arrays["ids"] = cp.asarray(read(p / "ids.npy"))
            arrays["diag"] = cp.asarray(read((p if i else root) / "diag.npy"))
            if i:
                raw = np.load(p / "K.npy", mmap_mode="r")
                a = arrays["K"] = cp.empty((171, ne), "f")
                for j in range(0, ne, 32768):
                    s = slice(j, j + 32768)
                    a[:, s] = cp.asarray(np.array(raw[s].T, order="C", copy=True))
                del raw
            else:
                arrays["K"] = cp.asarray(read(root / "hist.npy"))
        cp.cuda.get_current_stream().synchronize()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        self.part = cp.empty(2048 * 8, "d")
        self.axpy = cp.ElementwiseKernel("T p,float64 a,U v", "U out", "out=v+a*p", "add_scaled")
        self.n = info["nodes"] * 3
        print(
            "Ready",
            folder.name,
            self.n,
            "DOF",
            round(cp.get_default_memory_pool().used_bytes() / 2**30, 2),
            "GiB baseline",
            flush=True,
        )

    def matvec(self, i, x, y, clamp=True):
        a = self.data[i]
        double = x.dtype == np.float64
        f = np.float64 if double else np.float32
        k = self.kernels[double]
        y.fill(0)
        run(k["aux" if i else "brick"], a["ne"], a["cells"], a["K"], x, y, f(1 / 4**i))
        if not i:
            run(k["spring"], a["n"] // 2, self.link, self.area, f(self.kn), f(self.kt), x, y)
        if clamp:
            run(k["clamp"], a["n"], a["fix"], y)

    def cycle(self, i, r):
        cp = self.cp
        a = self.data[i]
        x = a["x"]
        if i == len(self.data) - 1:
            x.set(self.coarse(r.get()))
            return x
        b = self.data[i + 1]
        k = self.kernels[0]
        ri = a["tmp"]

        def smooth(rhs, add):
            run(
                k["inverse"],
                a["n"],
                a["fix"],
                a["diag"],
                self.link,
                self.nxt,
                self.area,
                np.float32(self.kn),
                np.float32(self.kt),
                rhs,
                x,
                np.float32(0.24 if i == 0 else 0.16),
                np.int32(add),
                np.int32(i == 0),
            )

        def residual():
            self.matvec(i, x, ri)
            cp.subtract(r, ri, out=ri)

        def transfer(src, dst, t):
            run(
                k["interpolate"],
                a["n"],
                np.int32(i == 0),
                np.int32(t),
                a["fix"],
                a["ids"],
                b["cells"],
                src,
                dst,
            )

        smooth(r, 0)
        residual()
        b["b"].fill(0)
        transfer(ri, b["b"], 1)
        run(k["clamp"], b["n"], b["fix"], b["b"])
        transfer(self.cycle(i + 1, b["b"]), x, 0)
        residual()
        smooth(ri, 1)
        return x

    def dot(self, x, y):
        self.kernels[0]["pairdot"]((2048,), (256,), (np.int32(x.size), x, y, self.part))
        return self.part.sum().item()

    def force(self, case, buf):
        cp = self.cp
        buf.fill(0)
        forces = self.desc["bc"]["cases"][case]
        if len(forces) != len(self.desc["bc"]["loads"]):
            raise ValueError("Expected one vector per patch")
        for i, force in enumerate(forces):
            p = self.folder / "mg"
            j = cp.asarray(np.load(p / f"patch{i}.npy"))
            w = cp.asarray(np.load(p / f"weights{i}.npy"))
            buf.reshape(-1, 3)[j] += w[:, None] * cp.asarray(force)
        return np.linalg.norm(forces, axis=1).sum()

    def solve(self, case, tol=1.0e-5, limit=50000, save_every=500, resume=False, progress=None):
        if not case.isidentifier() or not 0 < tol <= 1.0e-3:
            raise ValueError("Check case name or tolerance")
        cp = self.cp
        start = time.monotonic()
        base = self.folder / case
        base.mkdir(exist_ok=True)
        out = base / "solution.npy"
        x = cp.zeros(self.n, "d")
        buf = cp.empty_like(x)

        def save():
            tmp = base / "intermediate.npy"
            with tmp.open("wb") as f:
                np.lib.format.write_array_header_1_0(
                    f, dict(descr="<f8", fortran_order=False, shape=(self.n // 3, 3))
                )
                for j in range(0, self.n, 2**23):
                    x[j : j + 2**23].get().tofile(f)
            os.replace(tmp, out)

        if resume and out.exists():
            x.set(np.load(out, mmap_mode="r").ravel())
        total = self.force(case, buf)
        norm = cp.linalg.norm(buf).item()
        if norm <= 0:
            raise ValueError("Empty loads")
        r = cp.empty(self.n, "f")
        p = cp.empty_like(r)
        ap = cp.empty_like(r)

        def state(step, rel, verified):
            if not np.isfinite(rel):
                raise ArithmeticError("Diverged")
            data = dict(
                case=case,
                iterations=step,
                relative_residual=rel,
                elapsed_s=round(time.monotonic() - start, 2),
                verified=verified,
            )
            if progress is not None:
                progress(data)
            else:
                print(
                    case, step, "%.5g" % rel, "%.1fs" % data["elapsed_s"],
                    "true" if verified else "rec", flush=True,
                )
                atomic(base / "progress.json", data)
            return data

        i = 0
        while True:
            self.matvec(0, x, buf, False)
            fixed = self.data[0]["fix"]
            reactions = buf.reshape(-1, 3)[fixed.view(cp.bool_)].sum(0).get()
            run(self.kernels[1]["clamp"], self.n // 3, fixed, buf)
            for patch, f in enumerate(self.desc["bc"]["cases"][case]):
                m = self.folder / "mg"
                nodes = cp.asarray(np.load(m / f"patch{patch}.npy"))
                weights = cp.asarray(np.load(m / f"weights{patch}.npy"))
                buf.reshape(-1, 3)[nodes] -= weights[:, None] * cp.asarray(f)
            rel = cp.linalg.norm(buf).item() / norm
            cp.negative(buf, out=r, casting="unsafe")
            info = state(i, rel, True)
            equilibrium = (
                np.linalg.norm(reactions + np.sum(self.desc["bc"]["cases"][case], axis=0)) / total
            )
            if rel < tol and equilibrium < 1.0e-4:
                save()
                info.update(
                    reaction_N=reactions.tolist(),
                    force_imbalance=float(equilibrium),
                    tolerance=tol,
                    source=self.desc["source"],
                    converged=True,
                )
                atomic(base / "verified.json", info)
                return info
            if i >= limit:
                save()
                raise ArithmeticError("Not converged; checkpoint saved")
            restart = max(min(tol * 0.75, rel * 0.05), 1.0e-11)
            rho = None
            while i < limit:
                z = self.cycle(0, r)
                v = self.dot(r, z)
                if not v > 0:
                    raise ArithmeticError(f"Non-positive preconditioner {v}")
                if rho is None:
                    cp.copyto(p, z)
                else:
                    self.axpy(p, np.float64(v / rho), z, p)
                rho = v
                self.matvec(0, p, ap)
                energy = self.dot(p, ap)
                if not energy > 0:
                    raise ArithmeticError(f"Non-positive stiffness {energy}")
                alpha = np.float64(v / energy)
                self.axpy(p, alpha, x, x)
                self.axpy(ap, -alpha, r, r)
                i += 1
                estimate = np.sqrt(self.dot(r, r)) / norm
                if i % 25 == 0 or i == 1:
                    state(i, estimate, False)
                if save_every and i % save_every == 0:
                    save()
                if estimate < restart:
                    break


if __name__ == "__main__":
    for name in sys.argv[1:]:
        system = System(name)
        for c in system.desc["bc"]["cases"]:
            if not (Path(name) / c / "verified.json").exists():
                system.solve(c, resume=True)
        del system
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
