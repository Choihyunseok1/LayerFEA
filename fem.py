"""Linear static bed-frame solid FE and linear interfacial springs. N, mm, MPa."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from safety import margins


@dataclass(frozen=True)
class Material:
    # User-replaceable screening assumptions. No measured filament properties implied.
    modulus: float = 1800.0
    poisson: float = 0.32
    along: float = 650.0
    kn: float = 15000.0
    kt: float = 5500.0
    tensile: float = 8.0
    shear: float = 5.0
    bulk: float = 16.0

    def validate(self):
        if (
            not np.isfinite(list(asdict(self).values())).all()
            or min(self.modulus, self.kn, self.kt, self.tensile, self.shear, self.bulk)
            <= 0
            or self.along < 0
            or not -1 < self.poisson < 0.5
        ):
            raise ValueError("Invalid material properties")


def stiffness(mat):
    e, v = mat.modulus, mat.poisson
    mu = e / (2 * (1 + v))
    lam = 2 * mu * v / (1 - 2 * v)
    c = np.diag([2 * mu] * 3 + [mu] * 3)
    c[:3, :3] += lam
    a = np.arange(8) * np.pi / 8
    x, y = np.cos(a), np.sin(a)
    direction = np.zeros((8, 6))
    direction[:, [0, 1, 3]] = np.column_stack((x * x, y * y, x * y))
    return c[None, :, :] + mat.along * direction[:, :, None] * direction[:, None, :]


CORNERS = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)


def strain_matrix(xyz, size):
    # Engineering strain order xx, yy, zz, xy, yz, xz.
    d = np.empty((3, 8))
    for i in range(3):
        yz = [j for j in range(3) if j != i]
        d[i] = (
            CORNERS[:, i]
            * np.prod(1 + CORNERS[:, yz] * xyz[yz], axis=1)
            / (4 * size[i])
        )
    B = np.zeros((6, 24))
    B[0, 0::3], B[1, 1::3], B[2, 2::3] = d
    B[3, 0::3], B[3, 1::3] = d[1], d[0]
    B[4, 1::3], B[4, 2::3] = d[2], d[1]
    B[5, 2::3], B[5, 0::3] = d[0], d[2]
    return B


def solid_k(size, c):
    k = np.zeros((len(c), 24, 24))
    for g in CORNERS / np.sqrt(3):
        b = strain_matrix(g, size)
        k += b.T @ c @ b
    return k * (np.prod(size) / 8.0)


def assemble(m, mat):
    n = 3 * len(m["p"])
    ne = len(m["t"])
    ns = len(m["bond"])
    ii, jj = np.triu_indices(24)
    N = len(ii) * ne + 9 * ns
    row = np.empty(N, dtype=np.int32)
    col = np.empty_like(row)
    val = np.empty(N)
    pos = 0
    C = stiffness(mat)
    for h in np.unique(m["h"]):
        k = solid_k([*m["size"], h], C)[:, ii, jj]
        els = np.flatnonzero(m["h"] == h)
        for start in range(0, len(els), 2048):
            ix = els[start : start + 2048]
            dof = (3 * m["t"][ix, :, None] + np.arange(3, dtype=np.int32)).reshape(
                -1, 24
            )
            a, b = dof[:, ii], dof[:, jj]
            end = pos + a.size
            row[pos:end] = np.minimum(a, b).ravel()
            col[pos:end] = np.maximum(a, b).ravel()
            val[pos:end] = (m["frac"][ix] @ k).ravel()
            pos = end
    # Two traction components in shear; one in opening/compression.
    a, b = (3 * m["bond"][:, :, None] + np.arange(3)).transpose(1, 0, 2).reshape(2, -1)
    coeff = (m["area"][:, None] * [mat.kt, mat.kt, mat.kn]).ravel()
    for i, j, v in ((a, a, coeff), (b, b, coeff), (a, b, -coeff)):
        end = pos + len(v)
        row[pos:end] = i
        col[pos:end] = j
        val[pos:end] = v
        pos = end
    assert pos == N
    K = sp.coo_matrix((val, (row, col)), shape=(n, n)).tocsr()
    K.eliminate_zeros()
    return K


def linear(K, F, free, engine):
    A = K[free][:, free].tocsr()
    b = F[free].copy()
    if engine == "auto":
        from cuda_factor import try_cuda

        factor = try_cuda(A, b.shape[1])
        if factor is not None:
            try:
                return factor.solve(b), "cuDSS SPD"
            finally:
                factor.close()
    if engine != "scipy":
        try:
            dll = os.environ.get("PYPARDISO_MKL_RT")
            if dll and os.name == "nt":
                _handle = os.add_dll_directory(str(Path(dll).resolve().parent))
            import pypardiso
        except (ImportError, OSError):
            if engine == "mkl":
                raise
        else:
            solver = pypardiso.PyPardisoSolver(mtype=2)
            try:
                return solver.solve(A, b), "PARDISO SPD"
            finally:
                solver.free_memory(everything=True)
    if len(b) > 110000:
        raise RuntimeError(
            "Install pypardiso with MKL for this model, or reduce the region."
        )
    return sp.linalg.spsolve(
        A + sp.triu(A, k=1).T, b, permc_spec="MMD_AT_PLUS_A"
    ), "SciPy"


def weighted(v, w, q=0.99):
    if not len(v):
        return None
    ix = np.argsort(v)
    return float(v[ix[np.searchsorted(w[ix].cumsum(), q * w.sum())]])


def unit_fields(m, fixed, patches, mat=Material(), engine="auto"):
    """Factor once. Each patch contributes three independent, resultant-normalized tractions."""
    mat.validate()
    p, t, q = m["p"], m["t"], m["q"]
    fixed_nodes = np.unique(q[fixed])
    links = np.vstack(
        (np.column_stack((t[:, 0].repeat(7), t[:, 1:].ravel())), m["bond"])
    )
    n = len(p)
    graph = sp.coo_matrix((np.ones(len(links)), links.T), shape=(n, n))
    count, labels = sp.csgraph.connected_components(graph, directed=False)
    if len(np.unique(labels[fixed_nodes])) != count:
        raise ValueError(
            f"Unrestrained component among {count} bodies. Check actual layer overlap, sampling or fixture."
        )

    if not len(fixed_nodes):
        raise ValueError("Missing fixture")
    F = np.zeros((3 * n, 3 * len(patches)))
    areas = []
    for k, mask in enumerate(patches):
        faces = q[mask]
        if not len(faces):
            raise ValueError("No loaded faces in selected patch")
        if np.intersect1d(fixed_nodes, faces).size:
            raise ValueError("Load and fixture overlap")
        pts = p[faces]
        area = np.linalg.norm(
            np.cross(pts[:, 1] - pts[:, 0], pts[:, 3] - pts[:, 0]), axis=1
        )
        areas.append(area.sum())
        for i in range(3):
            np.add.at(F[:, 3 * k + i], 3 * faces + i, area[:, None] / (4 * area.sum()))
    free = np.ones(n, bool)
    free[fixed_nodes] = False
    free = free.repeat(3)
    U = np.zeros_like(F)
    pcg = None
    if engine == "auto":
        from layer_pcg import BACKEND, quick_solver

        pcg = quick_solver(m, mat, free)
    if pcg is not None:
        R = np.empty_like(F)
        try:
            for col in range(F.shape[1]):
                U[:, col], R[:, col] = pcg.solve(F[:, col])
            R -= F
            backend = BACKEND
        except (ArithmeticError, RuntimeError, MemoryError):
            pcg = None
    if pcg is None:
        K = assemble(m, mat)
        U[free], backend = linear(K, F, free, engine)
        R = K @ U + K.T @ U - K.diagonal()[:, None] * U - F
    residual = np.linalg.norm(R[free], axis=0) / np.linalg.norm(F, axis=0)
    reaction = R[~free].reshape(-1, 3, F.shape[1]).sum(0)
    err = np.linalg.norm(reaction + np.tile(np.eye(3), len(patches)), axis=0)
    if (
        not np.isfinite(U).all()
        or not np.isfinite(residual + err).all()
        or max(residual.max(), err.max()) > 1e-5
    ):
        raise RuntimeError("Singular or inaccurate solve. Check contact or fixture.")
    return dict(
        U=U,
        forces=F,
        fixed=fixed,
        patches=patches,
        areas=np.array(areas),
        reaction=reaction,
        backend=backend,
        residual=residual,
        count=count,
        dofs=int(free.sum()),
    )


def solve(m, fixed, loaded, force, mat=Material(), engine="auto"):
    return response(m, unit_fields(m, fixed, [loaded], mat, engine), force, mat)


def response(m, basis, loads, mat=Material()):
    p, t = m["p"], m["t"]
    coef = np.asarray(loads, float).ravel()
    if (
        not np.isfinite(coef).all()
        or coef.shape != (basis["U"].shape[1],)
        or not np.linalg.norm(coef)
    ):
        raise ValueError("Specify one finite XYZ vector for each patch")
    force = coef.reshape(-1, 3).sum(0)
    reaction = basis["reaction"] @ coef
    balance = np.linalg.norm(force + reaction) / np.linalg.norm(coef)
    residual = basis["residual"].max()
    backend = basis["backend"]
    count = basis["count"]
    fixed = basis["fixed"]
    active = np.flatnonzero(np.linalg.norm(coef.reshape(-1, 3), axis=1))
    loaded = np.logical_or.reduce([basis["patches"][i] for i in active])
    u = (basis["U"] @ coef).reshape(-1, 3)
    normal, shear, ratio, stress, vm, bulk_ratio = recover(m, u, mat)
    a = m["bond"][:, 0]
    interface = None
    if len(a):
        j = ratio.argmax()
        interface = dict(
            max_opening_MPa=float(normal.clip(min=0).max()),
            max_shear_MPa=float(shear.max()),
            max_index=float(ratio[j]),
            area_p99_index=weighted(ratio, m["area"]),
            critical_layers=m["pairs"][j].tolist(),
            critical_xyz_mm=p[a[j]].tolist(),
            critical_tributary_mm2=float(m["area"][j]),
            sum_overlap_mm2=float(m["area"].sum()),
        )
    summary = dict(
        backend=backend,
        components=count,
        nodes=len(p),
        elements=len(t),
        dofs=basis["dofs"],
        layers=len(np.unique(m["layer"])),
        interface_nodes=len(a),
        cell_xy_mm=m["size"].tolist(),
        heights_mm=np.unique(m["h"]).tolist(),
        load_patch_mm2=float(basis["areas"][active].sum()),
        patch_forces_N=coef.reshape(-1, 3).tolist(),
        force_N=force.tolist(),
        reaction_N=reaction.tolist(),
        relative_residual=float(residual),
        relative_imbalance=float(balance),
        max_displacement_mm=float(np.linalg.norm(u, axis=1).max()),
        bulk_vm_peak_MPa=float(vm.max()),
        bulk_max_index=float(bulk_ratio.max()),
        safety_factor=margins(vm.max(), mat.bulk, ratio.max(initial=0)),
        interface=interface,
    )
    return dict(
        u=u,
        normal=normal,
        shear=shear,
        ratio=ratio,
        vm=vm,
        bulk_ratio=bulk_ratio,
        fixed=fixed,
        loaded=loaded,
        stress=stress,
    ), summary


def recovery_plan(m, mat):
    # The per-cell road angles and the printed layer heights do not move with the load.
    f = m["frac"]
    tensors = np.einsum("nk,kij->nij", f / f.sum(1, keepdims=True), stiffness(mat))
    groups = [
        (np.flatnonzero(m["h"] == h), strain_matrix(np.zeros(3), [*m["size"], h]))
        for h in np.unique(m["h"])
    ]
    return tensors, groups


def recover(m, u, mat, plan=None):
    """Recover layer tractions and solid stresses from nodal displacements."""
    t = m["t"]
    a, b = m["bond"].T
    jump = u[b] - u[a]
    normal = mat.kn * jump[:, 2]
    shear = mat.kt * np.linalg.norm(jump[:, :2], axis=1)
    ratio = np.hypot(np.maximum(normal, 0) / mat.tensile, shear / mat.shear)
    # Mean strain at the cell centre, Cauchy stress in the filled part only.
    tensors, groups = plan if plan is not None else recovery_plan(m, mat)
    strain = np.empty((len(t), 6))
    for ix, B in groups:
        block = np.take(u, t[ix], axis=0).reshape(-1, 24)
        strain[ix] = np.einsum("ij,kj->ik", block, B)
    stress = np.einsum("nij,nj->ni", tensors, strain)
    x, y, z, xy, yz, xz = stress.T
    vm = np.sqrt(
        0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
        + 3 * (xy * xy + yz * yz + xz * xz)
    )
    bulk_ratio = vm / mat.bulk
    return normal, shear, ratio, stress, vm, bulk_ratio
