"""Layer streaming mesh for uniform-pitch sliced parts. All dimensions in bed mm."""

from pathlib import Path
import json
import numpy as np
from paths import read, raster
from layerfea import atomic


def discretize(source, folder, plate=1, object_id=None, pitch=0.32, sub=8):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    layers, meta = read(source, plate, object_id)
    if not 0 < pitch <= 1 or not 2 <= sub <= 15:
        raise ValueError("Check element size and subpixel resolution")
    if any(abs(d - layers[0][2]) > 1.0e-5 or i != j + 1 for j, (i, z, d, s) in enumerate(layers)):
        raise ValueError("Large-grid mode requires contiguous constant pitch starting at bed")
    height = round(layers[0][2], 6)
    x0, y0 = np.min(
        [s[:, :4].reshape(-1, 2).min(0) - s[:, 4].max() / 2 for _, _, _, s in layers], 0
    )
    x1, y1 = np.max(
        [s[:, :4].reshape(-1, 2).max(0) + s[:, 4].max() / 2 for _, _, _, s in layers], 0
    )
    nx, ny = np.ceil(np.array([x1 - x0, y1 - y0]) / pitch - 1.0e-7).astype(int)
    dx, dy = (x1 - x0) / nx, (y1 - y0) / ny
    return build_layers(folder, layers, meta, pitch, sub, (x0, y0), (nx, ny), (dx, dy, height))


def build_layers(folder, layers, meta, pitch, sub, origin, shape, size, progress=None):
    """Discretize a sliced part on its original bed grid, including archived roads."""
    x0, y0 = origin
    nx, ny = shape
    dx, dy, height = size
    yy, xx = (np.indices((sub, sub)).reshape(2, -1) + 0.5) / sub
    wt = (
        np.column_stack(((1 - xx) * (1 - yy), xx * (1 - yy), xx * yy, (1 - xx) * yy))
        * dx
        * dy
        / sub**2
    )
    prev = None
    ne = nn = nb = 0
    counts = []
    corner_delta = np.array([0, 1, nx + 2, nx + 1])
    moves = np.vstack([s for _, _, _, s in layers])
    np.savez(
        folder / "roads.npz", segments=moves, counts=np.array([len(s) for _, _, _, s in layers])
    )
    for index, z, d, seg in layers:
        if progress is not None:
            progress(index, len(layers))
        codes, weld = raster(seg, x0, y0, nx * sub, ny * sub, dx / sub, dy / sub, sub, 1.0)
        active = np.flatnonzero(weld.any(1))
        if not len(active):
            raise ValueError(f"Empty section {index}")
        iy, ix = np.divmod(active, nx)
        corners = (iy * (nx + 1) + ix)[:, None] + corner_delta
        node, inv = np.unique(corners.ravel(), return_inverse=True)
        block = codes[active]
        hist = np.column_stack([(block == k).sum(1) for k in range(1, 9)]).astype(np.uint8)
        area = np.zeros(len(node))
        upstream = np.full(len(node), -1, dtype=np.int32)
        if prev is not None:
            overlap = weld[active] & prev[0][active]
            area = np.bincount(inv.ravel(), weights=(overlap @ wt).ravel(), minlength=len(node))
            mask = area > 0
            upstream[mask] = np.searchsorted(prev[1], node[mask]) + prev[2]
            if not np.array_equal(prev[1][upstream[mask] - prev[2]], node[mask]):
                raise RuntimeError("Invalid bond correspondence")
        np.savez(
            folder / f"{index:04}.npz",
            cells=active.astype("i4"),
            xy=node.astype("i4"),
            corners=(inv.reshape(-1, 4) + nn).astype("i4"),
            hist=hist,
            link=upstream,
            area=area,
        )
        prev = (weld, node, nn)
        counts.append([len(active), len(node), int(np.count_nonzero(area))])
        ne += len(active)
        nn += len(node)
        nb += counts[-1][2]
        if nn > 2**30:
            raise ValueError("Nodal index capacity exceeded")
    info = dict(
        source=meta,
        pitch=pitch,
        sub=sub,
        origin=[x0, y0, 0.0],
        size=[dx, dy, height],
        shape=[int(nx), int(ny), len(layers)],
        elements=ne,
        columns=nn,
        nodes=nn * 2,
        bonds=nb,
        counts=counts,
    )
    atomic(folder / "grid.json", info)
    return info


def blocks(folder):
    folder = Path(folder)
    info = json.loads((folder / "grid.json").read_text(encoding="utf8"))
    elem = node = 0
    for k, (ne, nn, _) in enumerate(info["counts"]):
        with np.load(folder / f"{k + 1:04}.npz", allow_pickle=False) as data:
            yield k, slice(elem, elem + ne), slice(node, node + nn), dict(data)
        elem += ne
        node += nn


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("directory")
    p.add_argument("--plate", type=int, default=1)
    p.add_argument("--object-id")
    p.add_argument("--pitch", type=float, default=0.32)
    p.add_argument("--sub", type=int, default=8)
    args = p.parse_args()
    info = discretize(args.input, args.directory, args.plate, args.object_id, args.pitch, args.sub)
    print({k: v for k, v in info.items() if k not in ("source", "counts")})
