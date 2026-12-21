"""Complete a collinear pattern with its two transverse directions."""

from pathlib import Path
import numpy as np
from finesolve import System


def axes(forces):
    f = np.array(forces, float)
    axis = f[np.linalg.norm(f, axis=1).argmax()]
    axis = axis / np.linalg.norm(axis)
    weights = f @ axis
    if not np.allclose(f, weights[:, None] * axis):
        raise ValueError("Expected collinear patch forces")
    v = np.eye(3)[np.argmin(abs(axis))]
    v = v - axis * (axis @ v)
    v /= np.linalg.norm(v)
    return np.stack((axis, v, np.cross(axis, v))), weights


def transverse(folder):
    s = System(folder)
    cases = s.desc["bc"]["cases"]
    for name, f in list(cases.items()):
        frame, weights = axes(f)
        for i, axis in enumerate(frame[1:]):
            key = f"{name}_basis{i + 1}"
            if key in cases:
                raise ValueError("Reserved basis name")
            cases[key] = (axis * weights[:, None]).tolist()
            base = Path(folder) / key
            if not (base / "verified.json").exists():
                s.solve(key, resume=True)
    del s
    import cupy

    cupy.get_default_memory_pool().free_all_blocks()


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        transverse(p)
