"""Stream stresses, interface opening and shear onto an indexed G-code path atlas."""

from pathlib import Path

import numpy as np

from fem import Material, stiffness, strain_matrix, weighted
from fineaxes import axes
from finegrid import blocks
from finesolve import load
from layerfea import atomic
from modes import direction_peak
from safety import margins


def atlas(folder, out):
    folder = Path(folder)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    grid = load(folder / "grid.json")
    nx, ny, nz = grid["shape"]
    tx, ty = (nx + 7) // 8, (ny + 7) // 8
    table = np.full((nz, ty * tx), -1, "i4")
    address = np.empty(grid["elements"], "i4")
    start = 0
    for k, e, j, b in blocks(folder):
        y, x = np.divmod(b["cells"], nx)
        tile, inv = np.unique((y // 8) * tx + x // 8, return_inverse=True)
        table[k, tile] = np.arange(len(tile)) + start
        address[e] = (start + inv) * 64 + (y % 8) * 8 + x % 8
        start += len(tile)
    with np.load(folder / "roads.npz") as roads:
        segments = roads["segments"]
        counts = roads["counts"]
    if len(counts) != nz or sum(counts) != len(segments):
        raise ValueError("Missing toolpaths")
    np.savez(
        out / "surface.npz",
        address=address,
        table=table,
        segments=segments,
        counts=counts,
    )
    desc = load(folder / "mg" / "description.json")
    grid.update(
        tiles=start,
        segments=len(segments),
        material=desc["material"],
        fixtures=desc["bc"]["fix"],
        patches=desc["bc"]["loads"],
        layout="deposition-v1",
    )
    atomic(out / "surface.json", grid)


def inputs(folder, case, scan):
    grid = load(folder / "grid.json")
    desc = load(folder / "mg" / "description.json")
    fields = []
    checks = []
    for key in [case] + ([case + "_basis1", case + "_basis2"] if scan else []):
        meta = load(folder / key / "verified.json")
        if (
            not meta["converged"]
            or not meta["verified"]
            or meta["relative_residual"] > meta["tolerance"]
            or meta["force_imbalance"] > 1e-4
            or meta["source"] != grid["source"]["sha256"]
        ):
            raise ValueError("Unverified solution")
        u = np.load(folder / key / "solution.npy", mmap_mode="r")
        if u.shape != (grid["nodes"], 3):
            raise ValueError("Wrong solution size")
        if (folder / key / "audit.json").exists():
            meta["cpu"] = load(folder / key / "audit.json")
        fields.append(u)
        checks.append(meta)
    return grid, desc, Material(**desc["material"]), fields, checks


def tensors(b, j, U, C, B):
    a = b["corners"]
    nodes = np.column_stack((2 * a, 2 * a + 1))
    link = b["link"]
    good = link >= 0
    jump = np.stack(
        [u[2 * j.start : 2 * j.stop : 2][good] - u[2 * link[good] + 1] for u in U],
        axis=2,
    )
    v = np.stack([u[nodes].reshape(-1, 24) for u in U], axis=2)
    strain = B @ v
    h = b["hist"]
    D = ((h / h.sum(1, keepdims=True)) @ C.reshape(8, -1)).reshape(-1, 6, 6)
    x, y, z, xy, yz, zx = (D @ strain).transpose(1, 0, 2)
    vm = np.stack(
        (
            (x - y) / np.sqrt(2),
            (y - z) / np.sqrt(2),
            (z - x) / np.sqrt(2),
            np.sqrt(3) * xy,
            np.sqrt(3) * yz,
            np.sqrt(3) * zx,
        ),
        axis=1,
    )
    return vm, jump


def worst_pattern(folder, case):
    folder = Path(folder)
    grid, d, m, U, checks = inputs(folder, case, True)
    frame, w = axes(d["bc"]["cases"][case])
    C = stiffness(m)
    B = strain_matrix(np.zeros(3), grid["size"])
    best = -1
    for k, e, j, b in blocks(folder):
        vm, jump = tensors(b, j, U, C, B)
        t = (
            jump
            * np.array([m.kt / m.shear, m.kt / m.shear, m.kn / m.tensile])[
                None, :, None
            ]
        )
        for mode, values in [("bulk", vm / m.bulk), ("interface", t)]:
            if not len(values):
                continue
            peak, index, vec = direction_peak(values)
            if peak > best:
                if (mode == "interface" and t[index, 2] @ vec < 0) or (
                    mode == "bulk" and vec[0] < 0
                ):
                    vec = -vec
                best, axis, kind = peak, vec, mode
    return dict(
        index=best,
        coefficients=axis.tolist(),
        direction_xyz=(axis @ frame).tolist(),
        mode=kind,
    )


def export(folder, case, dest, mode="nominal", pattern=None, *, geometry=None):
    folder = Path(folder)
    dest = Path(dest)
    if mode not in ("nominal", "reverse", "weak"):
        raise ValueError(mode)
    grid, d, m, U, checks = inputs(folder, case, mode == "weak")
    if (
        load(dest.parent / "surface.json")["source"]["sha256"]
        != grid["source"]["sha256"]
    ):
        raise ValueError("Mismatched source")
    dest.mkdir(exist_ok=True, parents=True)
    f = np.array(d["bc"]["cases"][case])
    if mode == "weak":
        if pattern is None:
            pattern = worst_pattern(folder, case)
        coef = np.array(pattern["coefficients"])
        frame, w = axes(f)
        f = w[:, None] * (coef @ frame)
    else:
        coef = np.array([-1.0 if mode == "reverse" else 1.0])
        f = f * coef[0]
    C = stiffness(m)
    B = strain_matrix(np.zeros(3), grid["size"])
    # Rows are bulk (MPa), maximum nodal motion (mm), interface ratio, opening and shear (MPa).
    out = np.lib.format.open_memmap(
        dest / "surface_fields.npy", mode="w+", dtype="f4", shape=(5, grid["elements"])
    )
    nx, ny, nz = grid["shape"]
    dx, dy, dz = grid["size"]
    x0, y0, _ = grid["origin"]
    loc = np.zeros((5, 3))
    maxima = np.full(5, -1.0)
    peak_area = 0
    area_over = 0.0
    j0 = 0
    ratios = np.empty(grid["bonds"])
    areas = np.empty_like(ratios)
    prev = None
    for k, e, j, b in blocks(geometry if geometry is not None else folder):
        vm, jump = tensors(b, j, U, C, B)
        if len(U) == 1:
            u = U[0][2 * j.start : 2 * j.stop] * coef[0]
        else:
            u = sum(u[2 * j.start : 2 * j.stop] * c for u, c in zip(U, coef))
        a = b["corners"] - j.start
        out[0, e] = np.linalg.norm(vm @ coef, axis=1)
        out[1, e] = np.linalg.norm(u, axis=1).reshape(-1, 2).max(1)[a].max(1)
        for i in (0, 1):
            idx = np.argmax(out[i, e])
            if maxima[i] < out[i, e][idx]:
                maxima[i] = out[i, e][idx]
                y, x = divmod(int(b["cells"][idx]), nx)
                loc[i] = [x0 + (x + 0.5) * dx, y0 + (y + 0.5) * dy, (k + 0.5) * dz]
        good = b["link"] >= 0
        out[2:, e] = 0
        if np.any(good):
            dv = jump @ coef
            opening = np.maximum(dv[:, 2], 0) * m.kn
            shear = m.kt * np.linalg.norm(dv[:, :2], axis=1)
            ratio = np.hypot(opening / m.tensile, shear / m.shear)
            weight = b["area"][good]
            area_over += weight[ratio >= 1].sum()
            ratios[j0 : j0 + len(ratio)] = ratio
            areas[j0 : j0 + len(ratio)] = weight
            j0 += len(ratio)
            pj, pe, pa = prev
            lower = b["link"][good] - pj.start
            for i, v in enumerate((ratio, opening, shear), 2):
                idx = v.argmax()
                if v[idx] > maxima[i]:
                    maxima[i] = v[idx]
                    y, x = divmod(int(b["xy"][good][idx]), nx + 1)
                    loc[i] = [x0 + x * dx, y0 + y * dy, k * dz]
                    if i == 2:
                        peak_area = float(weight[idx])
                vals = np.zeros(j.stop - j.start)
                vals[good] = v
                out[i, e] = vals[a].max(1)
                vals = np.zeros(pj.stop - pj.start)
                vals[lower] = v
                out[i, pe] = np.maximum(out[i, pe], vals[pa].max(1))
        prev = (j, e, a)
    if j0 != grid["bonds"] or not np.all(np.isfinite(out)):
        raise ValueError("Incomplete solution")
    out.flush()
    if not j0:
        maxima[2:] = 0
    index = max(maxima[0] / m.bulk, maxima[2])
    if mode == "weak" and not np.isclose(index, pattern["index"], rtol=1e-5):
        raise ArithmeticError("Direction replay failed")
    info = dict(
        layout="deposition-v1",
        case=case,
        mode=mode,
        source=grid["source"]["sha256"],
        checks=checks,
        loads_N=f.tolist(),
        peak_xyz_mm=loc.tolist(),
        maxima=maxima.tolist(),
        peak_index=float(index),
        safety_factor=margins(maxima[0], m.bulk, maxima[2]),
        interface_area_p99=float(weighted(ratios, areas)) if j0 else 0,
        critical_tributary_mm2=peak_area,
        area_above_one_mm2=float(area_over),
        pattern=pattern,
        shape=grid["shape"],
        size=grid["size"],
    )
    atomic(dest / "result.json", info)
    print(case, mode, "peak", round(index, 5), "XYZ", loc[2].round(2), flush=True)
    return info
