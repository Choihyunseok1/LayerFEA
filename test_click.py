"""Mouse hit → exposed FE face → verified new static field, with no display required."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fineclick import ClickModel, contact
from finefields import atlas, export
from finegrid import discretize
from finesolve import System
from layerfea import atomic
from multibuild import pack


class ContactTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.p = self.root / "part"
        self.g = discretize(Path(__file__).with_name("coupon.gcode"), self.p)
        atomic(
            self.p / "cases.json",
            {
                "fix": [{"box": [-1, -1, 0, 5, 3, 0]}],
                "loads": [{"side": "Z+", "box": [-1, -1, 0.6, 5, 3, 0.6]}],
                "cases": {"original": [[0.0, 0.0, -1.0]]},
            },
        )
        pack(self.p, stop=12)
        atlas(self.p, self.p)

    def test_face_and_fixture(self):
        dx, dy, dz = self.g["size"]
        for point, face, area in [
            ([2, 1, 0.6], "Z+", dx * dy),
            ([-0.25, 1, 0.5], "X-", dy * dz),
            ([2, 2, 0.5], "Y+", dx * dz),
        ]:
            nodes, w, center, side, area0 = contact(self.p, self.g, point, 3, 0)
            self.assertEqual(side, face)
            self.assertAlmostEqual(area0, area)
            self.assertEqual(len(nodes), 4)
            np.testing.assert_allclose(w, 0.25)
            np.testing.assert_allclose(center, point)
        with self.assertRaisesRegex(ValueError, "고정면"):
            contact(self.p, self.g, [2, 1, 0], 1, 0.5)
        with self.assertRaises(ValueError):
            contact(self.p, self.g, [100, 100, 0.6], 3, 0)

    def test_portable_result(self):
        dest = self.root / "portable"
        atlas(self.p, dest)
        run = ClickModel(dest, self.root / "work", lambda _: None)
        self.assertTrue(run.restored)
        self.assertEqual(run.grid["counts"], self.g["counts"])
        self.assertEqual(run.grid["size"], self.g["size"])

    @unittest.skipUnless(
        os.environ.get("LAYERFEA_GPU_TEST") == "1", "requires CUDA and OpenGL"
    )
    def test_click_distinct_fields_and_restore(self):
        import moderngl

        from roadview import Scene

        film = self.p / "saved"
        System(self.p).solve("original", limit=1200)
        export(self.p, "original", film)
        path = film / "result.json"
        preserved = {
            p: p.read_bytes()
            for p in [
                path,
                self.p / "cases.json",
                self.p / "mg/description.json",
                film / "surface_fields.npy",
            ]
        }
        ctx = moderngl.create_standalone_context()
        self.addCleanup(ctx.release)
        scene = Scene(ctx, path)
        self.addCleanup(scene.close)
        scene.el = 90
        scene.center = np.array([2.0, 1.0, 0.6])
        scene.span = 2
        hit = scene.inspect(200, 100, 400, 200, contact=True)
        self.assertIsNotNone(hit)
        self.assertIsNone(scene.inspect(900, 800, 400, 200, contact=True))
        xyz, layer = hit
        self.assertEqual(layer, 3)
        model = ClickModel(self.p, self.root / "scratch", lambda _: None)
        self.assertFalse(model.restored)
        a, field = model.solve(xyz, layer, 0.32, [0, 0, -1], lambda _: None)
        b, shift = model.solve(
            xyz + [0.9, 0, 0], layer, 0.32, [0, 0, -1], lambda _: None
        )
        self.assertFalse(np.allclose(field, shift))
        for report, values in [(a, field), (b, shift)]:
            self.assertLess(report["checks"][0]["cpu"]["force_error_N"], 1e-4)
            np.testing.assert_allclose(values.max(axis=1), report["maxima"], rtol=1e-5)
            scene.set_case(path, computed=(self.p, report, values))
            scene.set_field(4)
            self.assertAlmostEqual(report["maxima"][0], scene.cap)
        scene.set_case(path)
        self.assertEqual(scene.report["case"], "original")
        for file, original in preserved.items():
            self.assertEqual(file.read_bytes(), original)


class LoadSummaryTests(unittest.TestCase):
    def test_zero_patches_and_couple(self):
        from desktop_ui import force_text

        loads = np.zeros((30, 3))
        loads[3] = [0.26, -0.38, 0.89]
        text, details = force_text(loads)
        self.assertEqual(text, "X +0.26   Y -0.38   Z +0.89 N")
        self.assertEqual(details, "")
        loads[0] = -loads[3]
        text, details = force_text(loads)
        self.assertIn("2곳", text)
        self.assertEqual(len(details.splitlines()), 2)
