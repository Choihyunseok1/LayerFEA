"""Numerical regressions for moving loads on sliced, layer-separated solids."""

import os
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fem import Material, solve
from livefea import MovingLoad
from mesh import build, select
from paths import read
from safety import bond_demand, factor, margins


class LiveResults(unittest.TestCase):
    def setUp(self):
        box = [0, 0, 0, 4, 2, 0.6]
        layers, _ = read(Path(__file__).with_name("coupon.gcode"), bounds=box)
        self.m = m = build(layers, box, pitch=0.5, sub=10)
        m["fixed"] = select(m, "X-")
        self.mat = Material()
        self.live = MovingLoad(m, asdict(self.mat), "scipy")
        self.addCleanup(self.live.close)
        self.top = np.flatnonzero(select(m, "Z+"))[-1]
        self.end = np.flatnonzero(select(m, "X+"))[0]

    def test_moving_traction_matches_new_static_system(self):
        for face, force in [
            (self.top, [0, 0, -2]),
            (self.end, [0.5, -1.0, 2.0]),
            (self.end, [-0.5, 1.0, -2.0]),
        ]:
            fields, summary = self.live.solve(face, 0.6, force)
            expected, report = solve(
                self.m, self.m["fixed"], fields["loaded"], force, self.mat, "scipy"
            )
            self.assertLess(summary["error"], 1e-8)
            self.assertAlmostEqual(summary["area"], report["load_patch_mm2"])
            for name in ("u", "normal", "shear", "ratio", "stress", "vm", "bulk_ratio"):
                np.testing.assert_allclose(
                    fields[name], expected[name], rtol=1e-8, atol=1e-9
                )
            sf = report["safety_factor"]
            self.assertAlmostEqual(
                sf["material_min"], self.mat.bulk / np.max(fields["vm"])
            )
            demand = bond_demand({**self.m, **fields})
            self.assertAlmostEqual(sf["interface_min"], float(factor(demand).min()))
            self.assertAlmostEqual(
                sf["combined_min"],
                float(factor(np.maximum(fields["bulk_ratio"], demand)).min()),
            )

    def test_amplitude_reuses_solution_and_rechecks(self):
        a, s = self.live.solve(self.top, 1, [0, 0, 1], False)
        self.assertIsNone(s["error"])

        def unexpected(_):
            self.fail("A change in magnitude must not refactor or solve")

        self.live.solver = unexpected
        b, s = self.live.solve(self.top, 1, [0, 0, 3], True)
        self.assertLess(s["error"], 1e-8)
        for name in ("vm", "ratio", "u"):
            np.testing.assert_allclose(3 * a[name], b[name])
        self.live.cache[next(iter(self.live.cache))][self.live.free] = 0.0
        with self.assertRaises(ArithmeticError):
            self.live.solve(self.top, 1, [0, 0, 3], True)

    def test_invalid_requests_and_boundary(self):
        for face, r, f in [
            (self.top, -1, [1, 0, 0]),
            (self.top, 1, [0] * 3),
            (self.top, 0, [1, 0, np.nan]),
            (np.flatnonzero(self.m["fixed"])[0], 0, [1, 0, 0]),
        ]:
            with self.assertRaises(ValueError):
                self.live.solve(face, r, f)
        one = self.live.surface.patch(self.end, 0)
        self.assertEqual(np.count_nonzero(one), 1)
        wide = self.live.surface.patch(self.top, 50)
        self.assertFalse(self.live.surface.blocked[wide].any())
        np.testing.assert_array_equal(self.m["side"][wide], 1)
        self.assertGreater(wide.sum(), 1)

    def test_zero_demand_has_no_finite_limit(self):
        self.assertTrue(np.isinf(factor(0)))
        self.assertIsNone(margins(0, 16, 0)["combined_min"])
        self.assertEqual(margins(16, 16, 2)["combined_min"], 0.5)
        self.assertEqual(margins(16, 16, 2)["governing"], "interface")

    def test_rapid_solver_checks_mesh_before_launch(self):
        from layer_pcg import levels

        fixed = ~self.live.free[::3]
        for altered in (
            {"area": self.m["area"][:-1]},
            {"frac": self.m["frac"][:, :-1]},
            {"h": np.arange(len(self.m["t"]))},
            {"bond": np.zeros_like(self.m["bond"])},
        ):
            with self.assertRaises(ValueError):
                list(levels({**self.m, **altered}, self.mat, fixed))

    def test_failed_iteration_retries_original_system(self):
        with (
            patch("layer_pcg.quick_solver") as fast,
            patch("livefea.try_cuda", return_value=None),
        ):
            fast.return_value.solve.side_effect = ArithmeticError("no convergence")
            engine = MovingLoad(self.m, asdict(self.mat))
            self.addCleanup(engine.close)
            actual, result = engine.solve(self.top, 0.6, [0, 0, -2])
            expected, _ = self.live.solve(self.top, 0.6, [0, 0, -2])
            fast.return_value.solve.assert_called_once()
            self.assertIsNone(engine.pcg)
            self.assertLess(result["error"], 1e-5)
            for key in ("vm", "u", "ratio", "bulk_ratio"):
                np.testing.assert_allclose(
                    actual[key], expected[key], rtol=2e-6, atol=2e-8
                )

    @unittest.skipUnless(
        os.environ.get("LAYERFEA_GPU_TEST") == "1" and sys.platform == "win32",
        "Requires Windows CUDA and NVRTC",
    )
    def test_layer_pcg_operator_reactions_and_reversal(self):
        from layer_pcg import PCG

        free = self.live.free
        pcg = PCG(self.m, self.mat, ~free[::3])
        K = self.live.K
        u = np.random.default_rng(82).normal(size=free.size)
        exact = K @ u + K.T @ u - K.diagonal() * u
        np.testing.assert_allclose(pcg.action(u), exact, rtol=1e-11, atol=1e-9)
        for force in ([0, 0, 1], [1, -0.5, -2], [-1, 0.5, 2]):
            b = np.zeros((len(self.m["p"]), 3))
            np.add.at(b, self.m["q"][self.top], np.array(force) / 4)
            disp, response = pcg.solve(b.ravel())
            cpu = np.zeros_like(disp)
            cpu[free] = self.live.solver(b.ravel()[free])
            reaction = K @ cpu + K.T @ cpu - K.diagonal() * cpu
            np.testing.assert_allclose(disp, cpu, rtol=2e-6, atol=2e-8)
            np.testing.assert_allclose(response, reaction, rtol=2e-6, atol=2e-8)
            np.testing.assert_array_equal(disp[~free], 0.0)

    @unittest.skipUnless(
        os.environ.get("LAYERFEA_GPU_TEST") == "1" and sys.platform == "win32",
        "optional Windows CUDA backend",
    )
    def test_device_load_reversal_multi_rhs_and_layer_recovery(self):
        from cuda_factor import CudaFactor, DeviceRecovery

        live = self.live
        A = live.K[live.free][:, live.free].tocsr()
        rng = np.random.default_rng(3)
        f = rng.normal(size=(A.shape[0], 3))
        gpu = CudaFactor(A, 3, warm=True)
        self.addCleanup(gpu.close)
        u = gpu.solve(f)
        np.testing.assert_allclose(u, live.solver(f), rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(gpu.solve(-f), -u, rtol=1e-8, atol=1e-10)
        dev = DeviceRecovery(self.m, self.mat, live.plan, live.K)
        for face, force in [(self.top, [0, 0, 1.0]), (self.end, [1.0, -0.5, -2.0])]:
            ref, summary = live.solve(face, 0.6, force, True)
            vals, _ = dev.evaluate(ref["u"].ravel(), True, False)
            full = ref["u"].ravel()
            np.testing.assert_allclose(
                vals, live.K @ full + live.K.T @ full - live.diag * full, atol=1e-10
            )
            for final in [False, True]:
                _, data = dev.evaluate(full, final, True)
                for name, x in zip(
                    ("normal", "shear", "ratio", "stress", "vm", "bulk_ratio"), data
                ):
                    np.testing.assert_allclose(x, ref[name], rtol=1e-8, atol=1e-9)
