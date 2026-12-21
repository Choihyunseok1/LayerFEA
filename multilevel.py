"""Energy-preserving operators for the out-of-core sliced mesh.

The fine grid has two independent trilinear faces per layer. The auxiliary
hierarchy is continuous across Z and only used as a preconditioner. It neither
replaces the fine equilibrium equations nor changes the weld footprint.
"""

from pathlib import Path
import json
import numpy as np
from fem import Material, solid_k, stiffness, strain_matrix, CORNERS
from finegrid import blocks

ORDER = np.array([0, 1, 3, 2, 4, 5, 7, 6])
SIGN = CORNERS[ORDER]
BITS = ((SIGN + 1) // 2).astype(np.int32)
PACK = np.triu_indices(18)


def modes(size):
    # 6 constant symmetric strains + 4 mixed trilinear coefficients per component.
    A = strain_matrix(np.zeros(3), size).reshape(6, 8, 3)[:, ORDER].reshape(6, 24)
    x, y, z = SIGN.T
    return np.vstack(
        (A, np.kron(np.array([x * y, x * z, y * z, x * y * z]) / (8 * size[0]), np.eye(3)))
    )


def operators(size, material=Material()):
    size = np.asarray(size)
    G = modes(size)
    Gi = np.linalg.pinv(G)
    k = (
        solid_k(size, stiffness(material))
        .reshape(8, 8, 3, 8, 3)[:, ORDER][:, :, :, ORDER]
        .reshape(8, 24, 24)
    )
    H = Gi.T @ k @ Gi
    H[abs(H) < 1e-10] = 0
    if not np.allclose(G.T @ H @ G, k, atol=1.0e-8):
        raise ArithmeticError("Strain basis failed")
    # A child interpolates the parent trilinear field at 8 distinct corners.
    T = []
    for shift in SIGN:
        p = np.prod((1 + (SIGN[:, None] + shift) * SIGN[None, :] * 0.5) * 0.5, axis=2)
        T.append(G @ np.kron(p, np.eye(3)) @ (2 * Gi))
    T = np.array(T)
    T[abs(T) < 1e-10] = 0
    return G, H, T, k


def encode(x, y, z):
    return (z.astype(np.int64) << 40) + (y.astype(np.int64) << 20) + x


def decode(keys):
    return np.column_stack((keys % 2**20, (keys >> 20) % 2**20, keys >> 40)).astype("i4")


def parent(keys):
    q = decode(keys)
    parity = (q & 1) @ np.array([1, 2, 4], dtype="i4")
    p, inv = np.unique(encode(*(q >> 1).T), return_inverse=True)
    return p, inv.astype("i4"), parity


def make_bricks(keys):
    delta = encode(*BITS.T)
    grid = np.unique((keys[:, None] + delta).ravel())
    return grid, np.searchsorted(grid, keys[:, None] + delta).astype("i4")


def load_grid(folder, bc):
    folder = Path(folder)
    info = json.loads((folder / "grid.json").read_text(encoding="utf8"))
    nx, ny, nz = info["shape"]
    n = info["columns"]
    ne = info["elements"]
    keys = np.empty(ne, "i8")
    cols = np.empty((ne, 4), "i4")
    hist = np.empty((ne, 8), "u1")
    links = np.empty(n, "i4")
    areas = np.empty(n, "f8")
    xy = np.empty(n, "i4")
    fixed = np.zeros((n, 2), "u1")
    loads = [[] for _ in bc["loads"]]
    dx, dy, dz = info["size"]
    x0, y0, _ = info["origin"]
    prev = None
    for k, e, j, b in blocks(folder):
        yy, xx = np.divmod(b["cells"], nx)
        keys[e] = encode(xx, yy, np.full(len(xx), k))
        cols[e] = b["corners"][:, [0, 1, 3, 2]]
        hist[e] = b["hist"]
        links[j] = b["link"]
        areas[j] = b["area"]
        xy[j] = b["xy"]

        def mask(spec, centroid=False):
            if centroid:
                x = x0 + (xx + 0.5) * dx
                y = y0 + (yy + 0.5) * dy
            else:
                x = x0 + (b["xy"] % (nx + 1)) * dx
                y = y0 + (b["xy"] // (nx + 1)) * dy
            x1, y1, z1, x2, y2, z2 = spec["box"]
            return (x >= x1 - 1e-6) & (x <= x2 + 1e-6) & (y >= y1 - 1e-6) & (y <= y2 + 1e-6)

        for i in [0, 1]:
            z = (k + i) * dz
            for spec in bc["fix"]:
                if spec["box"][2] - 1e-6 <= z <= spec["box"][5] + 1e-6:
                    fixed[j, i] |= mask(spec)
        for l, spec in enumerate(bc["loads"]):
            side = {"Z-": 0, "Z+": 1}[spec["side"]]
            if not spec["box"][2] - 1e-6 <= (k + side) * dz <= spec["box"][5] + 1e-6:
                continue
            sel = mask(spec, True)
            if side == 0 and prev is not None:
                sel &= ~np.isin(b["cells"], prev)
            if side == 1 and k + 1 < nz:
                with np.load(folder / f"{k + 2:04}.npz") as nxt:
                    sel &= ~np.isin(b["cells"], nxt["cells"])
            if sel.any():
                # Same geometric face traction used for the reference small model.
                loads[l].append((cols[e][sel] * 2 + side).ravel())
        prev = b["cells"]
    if not fixed.any():
        raise ValueError("Empty clamp")
    for l, spec in enumerate(bc["loads"]):
        if not loads[l]:
            raise ValueError("Missing patch " + str(spec))
        nodes, counts = np.unique(np.concatenate(loads[l]), return_counts=True)
        if fixed.ravel()[nodes].any():
            raise ValueError("Load overlaps fixture")
        loads[l] = (nodes, counts / counts.sum())
    return info, keys, cols, hist, links, areas, fixed, loads


def transfer(cols, inv, parity, n, first):
    # One owning parent plus base-three interpolation coordinates per node.
    ids = np.full(n, -1, "i4")
    width = 4 if first else 8
    for off in range(0, len(cols), 500000):
        s = slice(off, off + 500000)
        location = BITS[parity[s]] @ np.array([1, 3, 9], dtype="i4")
        out = inv[s] * 32 + location
        for i in range(width):
            ids[cols[s, i]] = out + int(BITS[i] @ [1, 3, 9])
    if ids.min() < 0:
        raise ArithmeticError("Missing interpolation owner")
    return ids


def coarse_fixed(ids, coarse, mask, n, first):
    ij = np.flatnonzero(mask.ravel())
    code = ids[ij // 2] + (ij % 2) * 9 if first else ids[ij]
    t = code & 31
    xyz = np.column_stack((t % 3, (t // 3) % 3, t // 9))
    f = np.zeros(n, "u1")
    for j, corner in enumerate(BITS):
        q = np.all(np.abs(xyz - corner * 2) <= 1, axis=1)
        f[coarse[code[q] >> 5, j]] = 1
    return f
