"""Approximate per-element envelope on a sliced part. No static solve or audit."""

import argparse
import json
from pathlib import Path

import numpy as np

from fem import Material
from finecheck import connectivity
from finefields import atlas
from finegrid import discretize
from layerfea import atomic
from live_preview import Preview
from multibuild import pack
from safety import margins


def contacts(folder, grid, count=6):
    # Topmost deposited face in each XY column, sampled across the physical part.
    nx, ny, nz = grid["shape"]
    height = np.zeros(nx * ny, dtype=np.int32)
    fixed = np.load(folder / "mg/0/fixed.npy", mmap_mode="r").ravel()
    for layer in range(1, nz + 1):
        with np.load(folder / f"{layer:04}.npz") as data:
            blocked = fixed[2 * data["corners"] + 1].any(axis=1)
            height[data["cells"]] = np.where(blocked, 0, layer)
    ids = np.flatnonzero(height)
    if not ids.size:
        raise ValueError("하중을 줄 수 있는 윗면이 없습니다. 고정 범위를 줄이세요.")
    ijk = np.column_stack([ids % nx + 0.5, ids // nx + 0.5, height[ids]])
    xyz = grid["origin"] + ijk * grid["size"]
    far = np.full(len(ids), np.inf)
    i = int(xyz[:, 2].argmax())
    for _ in range(min(count, len(ids))):
        yield xyz[i], int(height[ids[i]])
        np.minimum(far, np.sum((xyz - xyz[i]) ** 2, axis=1), out=far)
        i = int(far.argmax())


def scan(root, grid, force):
    model = Preview(root)
    cp = model.cp
    merged = cp.zeros_like(model.out)
    locations = []
    radius = 2 * max(grid["size"])
    for point, layer in contacts(model.src, grid):
        model.start(point, layer, radius)
        for step in range(24):
            model.correct(step % 3)
        for axis in np.eye(3):
            for sign in (1, -1):
                model.evaluate(axis * sign, 8)
                cp.maximum(merged, model.out, out=merged)
        locations.append(dict(xyz=point.tolist(), layer=layer))
    fields = merged.get() * force
    if not np.isfinite(fields).all() or not fields[0].any():
        raise ArithmeticError("근사 분포를 계산하지 못했습니다.")
    # Convert the actual peak element indices, in deposition order, to bed coordinates.
    peaks = fields.argmax(axis=1)
    end = np.cumsum([c[0] for c in grid["counts"]])
    points = []
    for index in peaks:
        z = int(np.searchsorted(end, index, side="right"))
        with np.load(model.src / f"{z + 1:04}.npz") as block:
            cell = block["cells"][index - (end[z - 1] if z else 0)]
        y, x = divmod(int(cell), grid["shape"][0])
        points.append(
            (grid["origin"] + (np.array([x, y, z]) + 0.5) * grid["size"]).tolist()
        )
    mx = fields.max(axis=1).tolist()
    report = dict(
        layout="deposition-v1",
        mode="approximate",
        case="overview",
        verified=False,
        source=grid["source"]["sha256"],
        size=grid["size"],
        shape=grid["shape"],
        locations=locations,
        radius_mm=radius,
        axes=["+X", "-X", "+Y", "-Y", "+Z", "-Z"],
        force_N=force,
        iterations_per_axis=8,
        maxima=mx,
        peak_xyz_mm=points,
        safety_factor=margins(mx[0], model.g["material"]["bulk"], mx[2]),
    )
    out = root / "overview"
    out.mkdir()
    np.save(out / "surface_fields.npy", fields)
    atomic(out / "result.json", report)
    return report


def run(source, spec, root, plate=1, object_id=None, pitch=0.8, sub=6):
    force = float(np.linalg.norm(spec["cases"]["load"][0]))
    if not np.isfinite(force) or force <= 0:
        raise ValueError("0보다 큰 하중을 설정하세요.")
    mat = Material(**spec.get("material", {}))
    mat.validate()
    root = Path(root)
    root.mkdir()
    folder = root / "grid"
    grid = discretize(source, folder, plate, object_id, pitch, sub)
    atomic(folder / "cases.json", dict(fix=spec["fix"], loads=[], cases={}))
    pack(folder, mat)
    if connectivity(folder)["free_columns"]:
        raise ValueError("고정되지 않은 부분이 있습니다. 고정 범위를 확인하세요.")
    atlas(folder, root)
    return scan(root, grid, force)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("spec", type=Path)
    parser.add_argument("-o", "--root", required=True)
    parser.add_argument("--plate", type=int, default=1)
    parser.add_argument("--object-id")
    parser.add_argument("--pitch", type=float, default=0.8)
    parser.add_argument("--sub", type=int, default=6)
    options = vars(parser.parse_args())
    options["spec"] = json.loads(options["spec"].read_text(encoding="utf-8"))
    run(**options)
