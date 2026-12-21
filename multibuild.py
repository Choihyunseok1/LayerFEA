"""Construct auxiliary element operators without forming a fine system matrix."""

import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from multilevel import operators, load_grid, make_bricks, parent, transfer, coarse_fixed, PACK
from fem import Material
from layerfea import atomic


def save(where, **arrays):
    for k, v in arrays.items():
        np.save(where / (k + ".npy"), v)


def pack(folder, mat=Material(), stop=4500):
    folder = Path(folder)
    bc = json.loads((folder / "cases.json").read_text(encoding="utf8"))
    info, keys, cells, hist, links, areas, fixed, loads = load_grid(folder, bc)
    G, H, T, k = operators(info["size"], mat)
    print(
        "Fine grid",
        len(cells),
        "active nodes",
        fixed.size,
        "fixed",
        int(fixed.sum()),
        "patch nodes",
        [len(v[0]) for v in loads],
        flush=True,
    )
    out = folder / "mg"
    out.mkdir(exist_ok=True)
    save(out, G=G, H=H, links=links, areas=areas, hist=hist)
    for i, (ind, w) in enumerate(loads):
        save(out, **{f"patch{i}": ind, f"weights{i}": w})
    counts = []
    scale = info["sub"] ** 2
    diag = np.zeros((len(links), 3), "f8")
    for a in range(0, len(cells), 100000):
        s = slice(a, a + 100000)
        local = (hist[s] @ np.diagonal(k, axis1=1, axis2=2)[:, :12] / scale).reshape(-1, 4, 3)
        for i in range(4):
            diag[cells[s, i]] += local[:, i]
    if np.min(diag) <= 0:
        raise ValueError("Non-positive fine diagonal")
    save(out, diag=diag.astype("f4"))
    del diag, links, areas
    lev = 0
    src = None
    while True:
        where = out / str(lev)
        where.mkdir(exist_ok=True)
        save(where, cells=cells, fixed=fixed)
        counts.append([len(keys), fixed.size])
        if lev > 0 and len(keys) <= stop:
            break
        pk, inv, parity = parent(keys)
        grid, ncell = make_bricks(pk)
        ids = transfer(cells, inv, parity, len(fixed), lev == 0)
        nf = coarse_fixed(ids, ncell, fixed, len(grid), lev == 0)
        if nf.all() and lev > 0:
            break
        save(where, ids=ids)
        n = len(pk)
        print("Coarsen", lev + 1, n, "nodes", len(grid), "clamped", int(nf.sum()), flush=True)
        where = out / str(lev + 1)
        where.mkdir(exist_ok=True)
        matfile = np.lib.format.open_memmap(where / "K.npy", mode="w+", dtype="f4", shape=(n, 171))
        order = np.argsort(inv, kind="stable")
        invsort = inv[order]
        diag = np.zeros((len(grid), 3))
        if not lev:
            reduced = np.stack([u.T @ H @ u for u in T])
            kernel = reduced[:, :, PACK[0], PACK[1]].reshape(64, 171) / scale
        # Parent energy is the sum of its occupied children's projected energies.
        # Work in the rigid-motion-free coordinates of each level.
        proj = G / 2 ** (lev + 1)
        diagmap = proj[PACK[0]] * proj[PACK[1]] * np.where(PACK[0] == PACK[1], 1, 2)[:, None]
        for a in range(0, n, 8192):
            end = min(a + 8192, n)
            count = end - a
            lo, hi = np.searchsorted(invsort, [a, end])
            indices = order[lo:hi]
            rows = invsort[lo:hi] - a
            if not lev:
                weights = np.zeros((count, 8, 8), "f8")
                weights[rows, parity[indices]] = hist[indices]
                values = weights.reshape(-1, 64) @ kernel
            else:
                values = np.zeros((count, 171), "f8")
                for j in range(8):
                    ok = parity[indices] == j
                    ids0 = indices[ok]
                    if not len(ids0):
                        continue
                    sub = np.empty((len(ids0), 18, 18), "f8")
                    sub[:, PACK[0], PACK[1]] = src[ids0]
                    sub[:, PACK[1], PACK[0]] = sub[:, PACK[0], PACK[1]]
                    child = T[j].T @ sub @ T[j]
                    values[rows[ok]] += child[:, PACK[0], PACK[1]]
            matfile[a:end] = values
            local = (values @ diagmap).reshape(count, 8, 3)
            for i in range(8):
                diag[ncell[a:end, i]] += local[:, i]
        if np.min(diag) <= 0:
            raise ArithmeticError("Invalid coarse diagonal")
        save(where, diag=diag.astype("f4"))
        matfile.flush()
        src = matfile
        lev += 1
        keys, cells, fixed = pk, ncell, nf
        del inv, ids, invsort, order, grid, diag, parity
        if lev > 10:
            raise ArithmeticError("Too many levels")
    desc = dict(levels=counts, material=asdict(mat), bc=bc, source=info["source"]["sha256"])
    atomic(out / "description.json", desc)
    return desc


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        pack(arg)
