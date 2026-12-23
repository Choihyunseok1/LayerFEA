"""Combine comparable load cases on the same deposition atlas, element by element."""

import json
from pathlib import Path

import numpy as np


def envelope(paths):
    paths = [Path(p) for p in paths]
    root = paths[0].parent.parent
    grid = json.loads((root / "surface.json").read_text(encoding="utf8"))
    if any(path.parent.parent != root for path in paths):
        raise ValueError("같은 격자의 결과만 합칠 수 있습니다.")
    reports = [json.loads(path.read_text(encoding="utf8")) for path in paths]
    approx = len(paths) == 1 and reports[0].get("mode") == "approximate"
    if len(paths) == 1 and not approx:
        return None
    shape = (5, grid["elements"])
    merged = None if approx else np.zeros(shape, dtype=np.float32)
    for path, report in zip(paths, reports):
        if report["source"] != grid["source"]["sha256"] or any(
            report[k] != grid[k] for k in ("size", "shape")
        ):
            raise ValueError("출력 경로와 결과 격자가 다릅니다.")
        if not approx:
            checks = report.get("checks", [])
            if not checks or not all(
                c.get("converged")
                and c.get("verified")
                and c.get("cpu", {}).get("relative_residual", np.inf) < 1e-5
                for c in checks
            ):
                raise ValueError("반력 검증이 없는 결과가 있어 합칠 수 없습니다.")
        values = np.load(path.with_name("surface_fields.npy"), mmap_mode="r")
        if values.shape != shape or not np.allclose(
            values.max(axis=1), report["maxima"], rtol=1e-5
        ):
            raise ValueError("분포와 최대값이 일치하지 않습니다.")
        if approx:
            # The scan already combined every direction. Keep its memory map.
            merged = values
        else:
            np.maximum(merged, values, out=merged)
    maxima = np.array([r["maxima"] for r in reports])
    magnitudes = [
        float(np.linalg.norm(r["loads_N"], axis=1).max()) for r in reports if not approx
    ]
    common = magnitudes and np.allclose(magnitudes, magnitudes[0])
    count = len(reports[0]["locations"]) if approx else len(paths)
    label = f"근사  ·  {count}곳 × 6방향" if approx else f"저장된 하중 조건 {count}개"
    force = reports[0]["force_N"] if approx else (magnitudes[0] if common else None)
    return (
        root,
        dict(
            source=grid["source"]["sha256"],
            size=grid["size"],
            shape=grid["shape"],
            maxima=maxima.max(axis=0),
            force_N=force,
            label=label,
            mode="overview",
            approximate=approx,
            peak_xyz_mm=[
                reports[i]["peak_xyz_mm"][j]
                for j, i in enumerate(maxima.argmax(axis=0))
            ],
        ),
        merged,
    )
