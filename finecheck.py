"""Independent checks on connectivity, load balance and reactions at the fine grid."""

from pathlib import Path
import numpy as np
import scipy.sparse as sp
from finesolve import load
from finegrid import blocks
from fem import Material, solid_k, stiffness
from layerfea import atomic


def connectivity(folder):
    mg = Path(folder) / "mg"
    cells = np.load(mg / "0/cells.npy", mmap_mode="r")
    link = np.load(mg / "links.npy", mmap_mode="r")
    fixed = np.load(mg / "0/fixed.npy", mmap_mode="r")
    valid = np.flatnonzero(link >= 0).astype("i4")
    n = len(link)
    row = np.concatenate((cells[:, 0], cells[:, 0], cells[:, 0], valid))
    col = np.concatenate((cells[:, 1], cells[:, 2], cells[:, 3], link[valid]))
    g = sp.coo_matrix((np.ones(len(row), "u1"), (row, col)), shape=(n, n)).tocsr()
    del row, col, valid
    count, labels = sp.csgraph.connected_components(g, directed=False)
    held = np.unique(labels[fixed.any(axis=1)])
    for i in range(len(load(mg / "description.json")["bc"]["loads"])):
        if not np.isin(labels[np.load(mg / f"patch{i}.npy") // 2], held).all():
            raise ValueError("Load on an unsupported island")
    return dict(
        components=int(count), held=len(held), free_columns=int((~np.isin(labels, held)).sum())
    )


if __name__ == "__main__":
    import sys

    for p in sys.argv[1:]:
        r = connectivity(p)
        print(p, r, flush=True)
        atomic(Path(p) / "connectivity.json", r)


def audit(folder, key, force, *, geometry=None):
    """Reassemble the forces per layer with the CPU element matrix, independently of CUDA."""
    folder = Path(folder)
    mg = folder / "mg"
    desc = load(mg / "description.json")
    info = load(folder / "grid.json")
    mat = Material(**desc["material"])
    nx = info["shape"][0]
    dx, dy, dz = info["size"]
    x0, y0, _ = info["origin"]
    ref = np.asarray(info["origin"]) + 0.5 * np.asarray(info["shape"]) * info["size"]
    K = solid_k(info["size"], stiffness(mat)) / info["sub"] ** 2
    u = np.load(folder / key / "solution.npy", mmap_mode="r")
    source = geometry if geometry is not None else folder
    fixed = np.load(source / "mg/0/fixed.npy", mmap_mode="r").reshape(-1)
    patches = [
        (np.load(mg / f"patch{i}.npy"), np.load(mg / f"weights{i}.npy")[:, None] * f)
        for i, f in enumerate(force)
    ]
    R = np.zeros(3)
    M = np.zeros(3)
    Ma = np.zeros(3)
    res = 0.0
    norm = 0.0

    def accumulate(block):
        j, b, y, k = block
        nonlocal R, M, Ma, res, norm
        jj = slice(2 * j.start, 2 * j.stop)
        mask = fixed[jj].astype(bool)
        fy, fx = np.divmod(b["xy"], nx + 1)
        p = np.empty_like(y)
        p[::2, 0] = p[1::2, 0] = x0 + dx * fx
        p[::2, 1] = p[1::2, 1] = y0 + dy * fy
        p[::2, 2] = k * dz
        p[1::2, 2] = (k + 1) * dz
        p -= ref
        if np.any(u[jj][mask]):
            raise ValueError("Nonzero displacement at support")
        R += y[mask].sum(0)
        M += np.cross(p[mask], y[mask]).sum(0)
        y[mask] = 0
        x = np.zeros_like(y)
        for ids, forces in patches:
            lo, hi = np.searchsorted(ids, [jj.start, jj.stop])
            if hi > lo:
                i = ids[lo:hi] - jj.start
                x[i] += forces[lo:hi]
                Ma += np.cross(p[i], forces[lo:hi]).sum(0)
        res += np.square(y - x).sum()
        norm += np.square(x).sum()

    prev = None
    for k, e, j, b in blocks(source):
        nodes = np.column_stack((2 * b["corners"], 2 * b["corners"] + 1))
        q = u[nodes].reshape(-1, 24)
        f = np.zeros_like(q)
        for a in range(8):
            ids = np.flatnonzero(b["hist"][:, a])
            if len(ids):
                f[ids] += (q[ids] @ K[a].T) * b["hist"][ids, a, None]
        y = np.zeros((2 * (j.stop - j.start), 3))
        for a in range(8):
            y[nodes[:, a] - 2 * j.start] += f[:, 3 * a : 3 * a + 3]
        if prev is not None:
            good = np.flatnonzero(b["link"] >= 0)
            upper = b["link"][good] * 2 + 1
            jump = u[2 * (j.start + good)] - u[upper]
            weld = b["area"][good, None] * jump * np.array([mat.kt, mat.kt, mat.kn])
            y[good * 2] += weld
            prev[2][upper - 2 * prev[0].start] -= weld
            accumulate(prev)
        prev = (j, b, y, k)
    accumulate(prev)
    scale = np.linalg.norm(force, axis=1).sum()
    metrics = dict(
        relative_residual=float(np.sqrt(res / norm)),
        reaction_N=R.tolist(),
        force_error_N=float(np.linalg.norm(R + np.sum(force, axis=0))),
        moment_error_Nmm=float(np.linalg.norm(M + Ma)),
    )
    if not (
        metrics["relative_residual"] < 1e-5
        and metrics["force_error_N"] < 1e-4 * scale
        and metrics["moment_error_Nmm"] < 1e-4 * scale * np.linalg.norm(ref - info["origin"])
    ):
        raise ArithmeticError("Independent equilibrium failed " + str(metrics))
    atomic(folder / key / "audit.json", metrics)
    return metrics
