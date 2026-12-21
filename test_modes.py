"""Regression checks for load envelopes, release travel, and couples."""

import unittest

import numpy as np

from fem import Material, response, unit_fields
from mesh import build, select, surface_patch
from modes import analyze, weakest
from paths import read
from test_layerfea import BOX, EXAMPLE


class TestModes(unittest.TestCase):
    def setUp(self):
        self.m = build(read(EXAMPLE)[0], BOX, sub=20)
        self.fix = select(self.m, "Z-")
        self.load = select(self.m, "Z+")
        self.mat = Material(modulus=1000, poisson=0, along=0, kn=1000)

    def test_snap(self):
        fields, d = analyze(
            self.m,
            self.fix,
            self.load,
            [0, 0, 1],
            self.mat,
            "scipy",
            travel=0.0026,
            root=[0, 0, 0, 4, 2, 0.25],
        )
        self.assertAlmostEqual(d["snap"]["press_N"], 8.0)
        self.assertAlmostEqual(d["snap"]["peak_tensile_strain_pct"], 0.1)
        self.assertAlmostEqual(d["root"]["bulk_vm_MPa"], 1.0)
        self.assertAlmostEqual(d["root"]["peak_bond_index"], 0.125)
        self.assertLess(d["reverse"]["interface"]["max_index"], 1e-9)
        self.assertGreaterEqual(d["weak_direction"]["peak_index"], d["interface"]["max_index"])
        self.assertEqual(fields["load_masks"].shape, (1, len(self.m["q"])))

    def test_hook_probe(self):
        # Probe halfway along an axial three-layer bar, at the top of layer two.
        m = self.m
        probe = surface_patch(m, "X+", [4, 0, 0.25, 4, 2, 0.35])
        _, d = analyze(
            m, self.fix, self.load, [0, 0, 3], self.mat, "scipy", travel=0.0013, probe=probe
        )
        self.assertAlmostEqual(d["snap"]["press_N"], 8.0)

    def test_sphere_envelope(self):
        for mat in [self.mat, Material(bulk=0.01)]:
            b = unit_fields(self.m, self.fix, [self.load], mat, "scipy")
            direction, mode, peak = weakest(self.m, b, mat, np.eye(3))

            def replay(axis):
                r, d = response(self.m, b, axis, mat)
                return max(r["bulk_ratio"].max(), r["ratio"].max())

            self.assertAlmostEqual(peak, replay(direction))
            self.assertAlmostEqual(np.linalg.norm(direction), 1.0)
            rng = np.random.default_rng(55)
            for v in rng.normal(size=(64, 3)):
                self.assertLessEqual(replay(v / np.linalg.norm(v)), peak + 1e-10)

    def test_couple(self):
        a = surface_patch(self.m, "Z+", [0, 0, 0.6, 1, 2, 0.6])
        b = surface_patch(self.m, "Z+", [3, 0, 0.6, 4, 2, 0.6])
        _, d = analyze(self.m, self.fix, a, [0, 0, 1], self.mat, "scipy", opposite=b)
        np.testing.assert_allclose(d["force_N"], 0, atol=1e-10)
        np.testing.assert_allclose(d["reaction_N"], 0, atol=1e-10)
        np.testing.assert_allclose(d["couple_Nmm"], [0, 3, 0], atol=1e-10)
        self.assertGreater(d["max_displacement_mm"], 0)
        with self.assertRaises(ValueError):
            analyze(self.m, self.fix, a, [0, 0, 1], self.mat, "scipy", opposite=a)

    def test_zero_travel(self):
        with self.assertRaises(ValueError):
            analyze(self.m, self.fix, self.load, [0, 0, 1], self.mat, "scipy", travel=0)
