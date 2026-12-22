"""Reuse a layer-aware solver or a direct factorization for moving tractions."""

from collections import OrderedDict

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from cuda_factor import DeviceRecovery, try_cuda
from fem import Material, assemble, recover, recovery_plan


class Surface:
    def __init__(self, mesh):
        self.m = mesh
        corners = mesh["p"][mesh["q"]]
        self.center = corners.mean(axis=1)
        self.area = np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 3] - corners[:, 0]),
            axis=1,
        )
        self.fixture = np.unique(mesh["q"][mesh["fixed"]])
        self.blocked = np.isin(mesh["q"], self.fixture).any(axis=1)
        self.grid = mesh["grid"][mesh["owner"]]
        self.tree = cKDTree(self.center)

    def patch(self, face, radius):
        """A connected disk of exterior faces on the selected plane, never across a gap."""
        if not (0 <= face < len(self.center) and np.isfinite(radius) and radius >= 0):
            raise ValueError("하중 위치와 반경을 확인하세요.")
        if self.blocked[face]:
            raise ValueError("고정면에서 떨어진 표면을 선택하세요.")
        m = self.m
        ids = np.array(self.tree.query_ball_point(self.center[face], radius + 1e-8))
        side = m["side"][face]
        axis = (2, 2, 1, 0, 1, 0)[side]
        ids = ids[
            (m["side"][ids] == side)
            & (abs(self.center[ids, axis] - self.center[face, axis]) < 1e-6)
        ]
        grid = self.grid
        connected = {tuple(k): i for k, i in zip(grid[ids], ids)}
        stack = [tuple(grid[face])]
        mask = np.zeros(len(self.center), bool)
        while stack:
            key = stack.pop()
            i = connected.pop(key, None)
            if i is None or self.blocked[i]:
                continue
            mask[i] = True
            for dim in range(3):
                if dim != axis:
                    for step in (-1, 1):
                        cell = list(key)
                        cell[dim] = int(cell[dim]) + step
                        stack.append(tuple(cell))
        return mask


class MovingLoad:
    def __init__(self, mesh, material, backend="auto"):
        self.mat = Material(**material)
        self.mat.validate()
        self.m = mesh
        self.surface = Surface(mesh)
        self.plan = recovery_plan(mesh, self.mat)
        self.last = None
        if not self.surface.fixture.size:
            raise ValueError("고정면이 없는 결과입니다.")
        free = np.ones(len(mesh["p"]), bool)
        free[self.surface.fixture] = False
        self.free = free.repeat(3)
        self.device = self.pardiso = self.cuda = self.pcg = None
        self.cache = OrderedDict()
        self.limit = max(1, min(16, 64 * 1024**2 // (8 * len(self.free))))
        if backend == "auto":
            from layer_pcg import BACKEND, quick_solver

            self.pcg = quick_solver(mesh, self.mat, self.free)
            if self.pcg is not None:
                self.backend = BACKEND
                return
        self._direct(backend)

    def _direct(self, backend):
        self.K = assemble(self.m, self.mat)
        A = self.K[self.free][:, self.free].tocsr()
        self.diag = self.K.diagonal()
        self.cuda = (
            try_cuda(A, warm=True) if backend in ("auto", "direct_gpu") else None
        )
        if backend == "direct_gpu" and self.cuda is None:
            raise RuntimeError("cuDSS unavailable")
        self.backend = "SciPy"
        if self.cuda is not None:
            self.backend = "CUDA · cuDSS"
            self.solver = self.cuda.solve
            try:
                self.device = DeviceRecovery(self.m, self.mat, self.plan, self.K)
            except (MemoryError, RuntimeError, ImportError, OSError):
                # A machine with cuDSS but no compiler can still use CPU stress recovery.
                self.device = None
            return
        if backend != "scipy":
            try:
                import pypardiso
            except (OSError, ImportError):
                pass
            else:
                self.backend = "MKL · PARDISO"
                self.pardiso = pypardiso.PyPardisoSolver(mtype=2)
                try:
                    self.pardiso.factorize(A)
                except Exception:
                    self.close()
                    raise
                self.solver = lambda rhs: self.pardiso.solve(A, rhs)
        if self.pardiso is None:
            if A.shape[0] > 110000:
                raise ValueError("이 모델 크기는 MKL과 pypardiso가 필요합니다.")
            self.solver = sparse.linalg.splu(
                (A + sparse.triu(A, k=1).T).tocsc(), permc_spec="MMD_AT_PLUS_A"
            ).solve

    def close(self):
        if self.cuda is not None:
            self.cuda.close()
            self.cuda = None
        if self.pardiso is not None:
            self.pardiso.free_memory(everything=True)
            self.pardiso = None
        self.pcg = self.device = None
        self.cache.clear()
        self.last = None
        self.solver = None

    def solve(self, face, radius, force, final=True):
        m, surf = self.m, self.surface
        force = np.asarray(force, float)
        mag = np.linalg.norm(force)
        if force.shape != (3,) or not np.isfinite(mag) or mag == 0:
            raise ValueError("0이 아닌 힘을 지정하세요.")
        direction = force / mag
        mask = surf.patch(face, radius)
        area = surf.area[mask]
        weights = area / area.sum()
        key = (mask.tobytes(), tuple(direction))
        rhs = np.zeros((len(m["p"]), 3))
        np.add.at(rhs, m["q"][mask], weights[:, None, None] * direction / 4)
        reaction = None
        if key not in self.cache:
            if self.pcg is not None:
                try:
                    unit, reaction = self.pcg.solve(rhs.ravel())
                except (ArithmeticError, RuntimeError, MemoryError):
                    self.pcg = None
                    self._direct("auto")
            if self.pcg is None:
                unit = np.zeros(len(self.free))
                unit[self.free] = self.solver(rhs.ravel()[self.free]).reshape(-1)
            if not np.isfinite(unit).all():
                raise ArithmeticError("해가 유효하지 않습니다. 고정 조건을 확인하세요.")
            if len(self.cache) >= self.limit:
                self.cache.popitem(last=False)
            self.cache[key] = unit
        self.cache.move_to_end(key)
        unit = self.cache[key]
        err = None
        changed = self.last is None or self.last[0] != key
        values = None
        if self.device is not None and (changed or final):
            reaction, values = self.device.evaluate(unit, final, changed)
        if final:
            if reaction is None and self.pcg is not None:
                reaction = self.pcg.action(unit)
            if reaction is None:
                K = self.K
                reaction = K @ unit + K.T @ unit - self.diag * unit
            diff = reaction - rhs.ravel()
            residual = np.linalg.norm(diff[self.free]) / np.linalg.norm(rhs)
            imbalance = np.linalg.norm(
                diff[~self.free].reshape(-1, 3).sum(0) + direction
            )
            err = float(max(residual, imbalance))
            if not np.isfinite(err) or err > 1e-5:
                raise ArithmeticError("반력 또는 잔차 검증에 실패했습니다.")
        u = unit.reshape(-1, 3) * mag
        if changed:
            if values is None:
                values = recover(m, unit.reshape(-1, 3), self.mat, self.plan)
            if not all(np.isfinite(v).all() for v in values):
                raise ArithmeticError(
                    "유효하지 않은 응력입니다. 입력과 고정면을 확인하세요."
                )
            self.last = (key, values)
        normal, shear, ratio, stress, vm, bulk = (v * mag for v in self.last[1])
        fields = dict(
            u=u,
            normal=normal,
            shear=shear,
            ratio=ratio,
            vm=vm,
            stress=stress,
            bulk_ratio=bulk,
            loaded=mask,
            load_masks=mask[None],
        )
        return fields, dict(
            backend=self.backend,
            force_N=force.tolist(),
            location=weights @ surf.center[mask],
            area=area.sum(),
            error=err,
            displacement=np.linalg.norm(u, axis=1).max(),
        )
