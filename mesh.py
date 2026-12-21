"""Layer-separated trilinear hexahedra, bed coordinates in mm."""

import numpy as np

from paths import raster

# Outward normals. Contact springs connect duplicate nodes on successive layers.
SIDES = ("Z-", "Z+", "Y-", "X+", "Y+", "X-")
QUADS = np.array(
    [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
)


def build(layers, bounds=None, pitch=1.0, sub=10, neck=1.00, max_elements=160000):
    if not (0 < pitch <= 50 and 2 <= sub <= 64 and 0 < neck <= 1):
        raise ValueError("Check pitch, subpixels (2..64) and contact width ratio (0..1].")
    if bounds is None:
        x0, y0 = np.min(
            [(s[:, :4].reshape(-1, 2).min(0) - s[:, 4].max() / 2) for _, _, _, s in layers], 0
        )
        x1, y1 = np.max(
            [(s[:, :4].reshape(-1, 2).max(0) + s[:, 4].max() / 2) for _, _, _, s in layers], 0
        )
    else:
        x0, y0, z0, x1, y1, z1 = map(float, bounds)
        if not (x1 > x0 and y1 > y0 and z1 > z0):
            raise ValueError("Empty bounds")
    nx, ny = [int(np.ceil(span / pitch - 1.0e-7)) for span in (x1 - x0, y1 - y0)]
    if nx * ny * sub**2 > 25000000:
        raise ValueError("Reduce bounds or use a coarser pitch.")
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    # Lump each welded subpixel onto the four interface nodes with bilinear weights.
    yy, xx = (np.indices((sub, sub)).reshape(2, -1) + 0.5) / sub
    weights = (
        np.column_stack(((1 - xx) * (1 - yy), xx * (1 - yy), xx * yy, (1 - xx) * yy))
        * dx
        * dy
        / sub**2
    )
    prev = None
    offset = 0
    total = 0
    grids = []
    coords = []
    cells = []
    fractions = []
    ids = []
    heights = []
    bonds = []
    areas = []
    pairs = []
    for iz, (index, z, dz, seg) in enumerate(layers):
        # Bridge beads can have a larger nominal height than the layer pitch.
        # Bound their height at the preceding occupied plane; do not double-count material.
        h = round(min(float(np.median(seg[:, 5])), z - layers[iz - 1][1] if iz else dz), 5)
        if h <= 0:
            raise ValueError("Nonpositive model layer pitch")
        codes, weld = raster(seg, x0, y0, nx * sub, ny * sub, dx / sub, dy / sub, sub, neck)
        active = np.flatnonzero(codes.any(1))
        if not len(active):
            prev = None
            continue
        total += len(active)
        if total > max_elements:
            raise ValueError(
                f"More than {max_elements} elements. Crop a local region with --bounds or increase --pitch."
            )
        iy, ix = np.divmod(active, nx)
        base = iy * (nx + 1) + ix
        corners = base[:, None] + np.array([0, 1, nx + 2, nx + 1])
        grid_id, inv = np.unique(corners.ravel(), return_inverse=True)
        bottom = (offset + 2 * inv.reshape(-1, 4)).astype(np.int32)
        yy, xx = np.divmod(grid_id, nx + 1)
        pts = np.column_stack((x0 + xx * dx, y0 + yy * dy, np.full(len(xx), z - h))).repeat(
            2, axis=0
        )
        pts[1::2, 2] = z
        coords.append(pts)
        grids.append(np.column_stack((ix, iy, np.full(len(ix), index))))
        cells.append(np.column_stack((bottom, bottom + 1)))
        ids.append(np.full(len(ix), index, dtype=np.int32))
        heights.append(np.full(len(ix), h))
        block = codes[active]
        fractions.append(np.column_stack([(block == j).mean(1) for j in range(1, 9)]))
        weld[~codes.any(1)] = False
        if prev is not None and abs(prev[0] - (z - h)) < 1.0e-5:
            other = prev[1]
            overlap = weld[active] & other[active]
            area = np.bincount(
                corners.ravel(), weights=(overlap @ weights).ravel(), minlength=(nx + 1) * (ny + 1)
            )
            joined = np.flatnonzero(area > 0)
            if len(joined):
                a = prev[2][joined]
                b = offset + 2 * np.searchsorted(grid_id, joined)
                bonds.append(np.column_stack((a, b)).astype(np.int32))
                areas.append(area[joined])
                pairs.append(np.tile([prev[3], index], (len(joined), 1)).astype(np.int32))
        idx = np.full((nx + 1) * (ny + 1), -1, np.int32)
        idx[grid_id] = offset + 2 * np.arange(len(grid_id)) + 1
        prev = (z, weld, idx, index)
        offset += len(pts)
    if not total:
        raise ValueError("No deposited samples. Check bounds and sampling.")
    p = np.vstack(coords)
    t = np.vstack(cells)
    grid = np.vstack(grids)
    # External quads, omitting internal faces in occupied adjacent cells.
    key = (grid[:, 2] * (ny + 2) + grid[:, 1]) * (nx + 2) + grid[:, 0]
    plane = (nx + 2) * (ny + 2)
    owner = []
    side = []
    quads = []
    for i, step in enumerate((-plane, plane, -nx - 2, 1, nx + 2, -1)):
        mask = ~np.isin(key + step, key)
        owner.append(np.flatnonzero(mask))
        side.append(np.full(mask.sum(), i, dtype=np.uint8))
        quads.append(t[mask][:, QUADS[i]])
    return dict(
        p=p,
        t=t,
        grid=grid,
        frac=np.vstack(fractions),
        layer=np.concatenate(ids),
        h=np.concatenate(heights),
        bond=np.vstack(bonds) if bonds else np.empty((0, 2), np.int32),
        area=np.concatenate(areas) if areas else np.empty(0),
        pairs=np.vstack(pairs) if pairs else np.empty((0, 2), np.int32),
        size=np.array([dx, dy]),
        q=np.vstack(quads),
        owner=np.concatenate(owner),
        side=np.concatenate(side),
    )


def select(m, side, patch=None):
    """Select only outermost plane of a side, then clip by face centers."""
    xyz = m["p"][m["q"]].mean(1)
    i = "XYZ".index(side[0])
    edge = m["p"][:, i].min() if side[1] == "-" else m["p"][:, i].max()
    mask = (m["side"] == SIDES.index(side)) & np.isclose(xyz[:, i], edge, atol=1e-5, rtol=0)
    if patch is not None:
        lo, hi = np.array(patch).reshape(2, 3)
        mask &= ((xyz >= lo - 1e-7) & (xyz <= hi + 1e-7)).all(1)
    if not mask.any():
        raise ValueError(f"No selected faces on {side} at {edge:g} mm. Check bed coordinates.")
    return mask


def surface_patch(m, side, bounds):
    xyz = m["p"][m["q"]].mean(1)
    lo, hi = np.asarray(bounds, float).reshape(2, 3)
    mask = (m["side"] == SIDES.index(side)) & ((xyz >= lo - 1e-6) & (xyz <= hi + 1e-6)).all(1)
    if not mask.any():
        raise ValueError("No surface of the chosen orientation in this box.")
    return mask
