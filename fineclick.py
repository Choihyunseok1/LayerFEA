"""Apply a surface traction to a full-resolution sliced model, without altering its saved cases."""

import os
from pathlib import Path

import numpy as np

from fem import Material
from finecheck import audit, connectivity
from finefields import atlas, export
from finegrid import build_layers
from finesolve import System, load
from layerfea import atomic
from multibuild import pack

CACHE = (
    Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    / "LayerFEA"
    / "grids.json"
)


def grid_for(geo, g):
    """Only reuse native FE data with the same deposition, material and supports."""
    candidates = [geo / "grid", geo]
    if CACHE.is_file():
        try:
            path = load(CACHE).get(str(geo.resolve()))
            if path:
                candidates.append(Path(path))
        except (OSError, ValueError, AttributeError):
            pass
    for folder in candidates:
        try:
            grid = load(folder / "grid.json")
            desc = load(folder / "mg/description.json")
            if (
                all(
                    grid[k] == g[k]
                    for k in (
                        "source",
                        "size",
                        "shape",
                        "origin",
                        "sub",
                        "counts",
                        "bonds",
                        "elements",
                    )
                )
                and desc["material"] == g["material"]
                and desc["bc"]["fix"] == g["fixtures"]
                and desc["source"] == g["source"]["sha256"]
                and (folder / "mg/0/fixed.npy").is_file()
                and (folder / "0001.npz").is_file()
            ):
                return folder
        except (OSError, ValueError, KeyError):
            continue


def rebuild(geo, g, folder, progress):
    """For portable results, use the saved extrusion paths and original grid spacing."""
    folder.mkdir()
    with np.load(geo / "surface.npz") as data:
        counts = data["counts"]
        paths = data["segments"].astype(float, copy=False)
    if len(counts) != g["shape"][2] or counts.sum() != len(paths):
        raise ValueError("저장된 압출 경로가 불완전합니다.")
    dz = g["size"][2]
    layers = [
        (i, i * dz, dz, s)
        for i, s in enumerate(np.split(paths, np.cumsum(counts)[:-1]), 1)
    ]
    build_layers(
        folder,
        layers,
        g["source"],
        g["pitch"],
        g["sub"],
        g["origin"][:2],
        g["shape"][:2],
        g["size"],
        lambda i, n: progress(f"격자 준비  {i} / {n}층"),
    )
    atomic(folder / "cases.json", {"fix": g["fixtures"], "loads": [], "cases": {}})
    progress("층간 접합 계산 중")
    pack(folder, Material(**g["material"]))
    if connectivity(folder)["free_columns"]:
        raise ValueError("고정되지 않은 부분이 있습니다.")
    atlas(folder, folder)
    return folder


def contact(folder, grid, xyz, layer, radius):
    """Choose the nearest *exposed* face, then connected coplanar faces in a disk."""
    xyz = np.asarray(xyz, float)
    size = np.array(grid["size"])
    orig = np.array(grid["origin"])
    nx, ny, nz = grid["shape"]
    if (
        not 1 <= layer <= nz
        or xyz.shape != (3,)
        or not np.isfinite(xyz).all()
        or not np.isfinite(radius)
        or radius < 0
    ):
        raise ValueError("하중 위치를 다시 선택하세요.")
    ijk = (xyz - orig) / size
    cx, cy = np.floor(ijk[:2]).astype(int)
    cz = layer - 1
    blocks = {}

    def corners(cell):
        x, y, z = cell
        if not (0 <= x < nx and 0 <= y < ny and 0 <= z < nz):
            return None
        if z not in blocks:
            with np.load(folder / f"{z + 1:04}.npz") as d:
                blocks[z] = (d["cells"], d["corners"])
        keys, nodes = blocks[z]
        i = keys.searchsorted(y * nx + x)
        return nodes[i] if i < len(keys) and keys[i] == y * nx + x else None

    normals = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
    best = None
    for x in range(cx - 1, cx + 2):
        for y in range(cy - 1, cy + 2):
            cell = np.array([x, y, cz])
            if corners(cell) is None:
                continue
            for n in normals:
                if corners(cell + n) is not None:
                    continue
                delta = np.abs((cell + 0.5 + 0.5 * n) - ijk)
                dist = np.linalg.norm(np.maximum(0, delta - 0.5 * (1 - abs(n))) * size)
                if best is None or dist < best[0]:
                    best = (dist, cell, n)
    if best is None or best[0] > 0.8 * max(size):
        raise ValueError("실제 외벽을 선택하세요.")
    _, cell, n = best
    axis = int(np.argmax(abs(n)))
    side = "XYZ"[axis] + ("+" if n[axis] > 0 else "-")
    tangents = normals[normals[:, axis] == 0]
    pending = [cell]
    seen = set()
    faces = []
    centers = []
    local = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    fixed = np.load(folder / "mg/0/fixed.npy", mmap_mode="r").ravel()
    while pending:
        q = pending.pop()
        key = tuple(q)
        if key in seen:
            continue
        seen.add(key)
        if np.linalg.norm((q - cell) * size) > radius + 1e-9:
            continue
        ids = corners(q)
        if ids is None or corners(q + n) is not None:
            continue
        if axis == 2:
            face = ids * 2 + int(n[2] > 0)
        else:
            edge = ids[local[:, axis] == int(n[axis] > 0)] * 2
            face = np.r_[edge, edge + 1]
        if fixed[face].any():
            if not faces:
                raise ValueError("고정면입니다. 다른 곳을 눌러 주세요.")
            continue
        faces.append(face)
        centers.append(orig + (q + 0.5 + 0.5 * n) * size)
        pending.extend(q + tangents)
    nodes, counts = np.unique(np.concatenate(faces), return_counts=True)
    area = float(len(faces) * np.prod(size[n == 0]))
    return nodes, counts / counts.sum(), np.mean(centers, axis=0), side, area


class ClickModel:
    def __init__(self, geo, work, progress):
        self.geo = Path(geo)
        g = load(self.geo / "surface.json")
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        if self.work.resolve() == self.geo.resolve():
            raise ValueError("별도의 임시 해석 폴더가 필요합니다.")
        src = grid_for(self.geo, g)
        if src is not None and self.work.resolve() == src.resolve():
            raise ValueError("원본 격자는 수정할 수 없습니다.")
        self.restored = src is None
        if self.restored:
            src = rebuild(self.geo, g, self.work / "reconstructed", progress)
        self.src = src
        self.grid = load(src / "grid.json")
        self.where = self.geo if not self.restored else src
        self.system = None
        (self.work / "mg").mkdir(exist_ok=True)
        atomic(self.work / "grid.json", self.grid)
        atomic(self.work / "surface.json", load(self.where / "surface.json"))

    def solve(self, point, layer, radius, direction, progress):
        nodes, weights, at, side, area = contact(
            self.src, self.grid, point, layer, radius
        )
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if direction.shape != (3,) or not np.isfinite(norm) or norm == 0:
            raise ValueError("힘 방향을 선택하세요.")
        if self.system is None:
            progress("GPU 준비 중")
            self.system = System(self.src)
            # The model and hierarchy are read-only. Store only the new RHS and output in scratch.
            self.system.folder = self.work
        force = [(direction / norm).tolist()]
        desc = self.system.desc
        desc["bc"] = {
            "fix": desc["bc"]["fix"],
            "loads": [{"side": side, "center": at.tolist()}],
            "cases": {"click": force},
        }
        mg = self.work / "mg"
        atomic(mg / "description.json", desc)
        np.save(mg / "patch0.npy", nodes)
        np.save(mg / "weights0.npy", weights)
        self.system.solve(
            "click",
            save_every=0,
            progress=lambda d: progress(f"해석 중  ·  {d['elapsed_s']:.0f}초"),
        )
        progress("반력 검증 중")
        audit(self.work, "click", force, geometry=self.src)
        progress("응력 분포 계산 중")
        out = self.work / "current"
        report = export(self.work, "click", out, geometry=self.src)
        report.update(
            contact_mm=at.tolist(), area_mm2=area, side=side, rebuilt=self.restored
        )
        return report, np.load(out / "surface_fields.npy")
