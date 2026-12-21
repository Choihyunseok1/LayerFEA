"""Run python -m unittest -v. No network, credentials, machine or Codex access."""

import json
import subprocess
import sys
import tempfile
import unittest
import uuid
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fem import Material, solve
from layerfea import HIDDEN, command_for_codex, deliver
from mesh import build, select
from paths import raster, read

BASE = Path(__file__).parent
EXAMPLE = BASE / "coupon.gcode"
BOX = [0, 0, 0, 4, 2, 0.6]


class Validation(unittest.TestCase):
    def coupon(self, neck=1.0, vertical=False):
        g, meta = read(EXAMPLE, bounds=BOX)
        if vertical:
            for _, _, _, seg in g:
                seg[:] = seg[:, [1, 0, 3, 2, 4, 5]]
                seg[:, [0, 2]] *= 2
                seg[:, [1, 3]] /= 2
                seg[:, 4] = 1.0
        return build(g, BOX, pitch=1.0, sub=20, neck=neck)

    def test_tension_in_series(self):
        # A = 8 mm², σ = 1 MPa. Three solid layers and two interfaces in series.
        m = self.coupon()
        r, s = solve(
            m,
            select(m, "Z-"),
            select(m, "Z+"),
            [0, 0, 8],
            Material(modulus=1000, poisson=0, along=0, kn=1000),
            engine="scipy",
        )
        self.assertAlmostEqual(s["max_displacement_mm"], 0.6 / 1000 + 2 / 1000, places=11)
        np.testing.assert_allclose(r["normal"], 1, atol=1e-9)
        np.testing.assert_allclose(r["shear"], 0, atol=1e-9)
        self.assertLess(s["relative_imbalance"], 1e-10)

    def test_contact_area_and_no_tensile_damage_in_compression(self):
        m = self.coupon(neck=0.6)
        self.assertAlmostEqual(m["area"].sum(), 2 * 8 * 0.6)
        r, s = solve(
            m,
            select(m, "Z-"),
            select(m, "Z+"),
            [0, 0, -8],
            Material(poisson=0, along=0),
            engine="scipy",
        )
        self.assertTrue(np.all(r["normal"] < 0))
        self.assertLess(r["ratio"].max(), 1e-9)
        self.assertAlmostEqual(s["max_displacement_mm"], 0.6 / 1800 + 2 / (0.6 * 15000), places=10)

    def test_path_direction(self):
        def pull(rotated):
            m = self.coupon(vertical=rotated)
            r, s = solve(
                m,
                select(m, "X-"),
                select(m, "X+"),
                [1.2, 0, 0],
                Material(modulus=1000, poisson=0, along=500),
                engine="scipy",
            )
            return s["max_displacement_mm"]

        self.assertAlmostEqual(pull(False), 4 / 1500, places=10)
        self.assertAlmostEqual(pull(True), 4 / 1000, places=10)

    def test_support_excluded_and_plate_selection(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "x.gcode.3mf"
            with zipfile.ZipFile(f, "w") as z:
                z.writestr("Metadata/plate_2.gcode", EXAMPLE.read_bytes())
            with self.assertRaises(ValueError):
                read(f)
            g, m = read(f, plate=2, object_id=1)
            self.assertEqual(len(g), 3)
            self.assertEqual(m["excluded"], {"Support interface": 1})
            self.assertEqual(sum(len(a) for _, _, _, a in g), 12)
            self.assertEqual(max(a[:, 2].max() for _, _, _, a in g), 4)

    def test_arc_absolute_e_and_retract(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "arc.gcode"
            f.write_text(
                "; Z_HEIGHT: 0.2\n; LAYER_HEIGHT: 0.2\n; LINE_WIDTH: 0.4\n; FEATURE: Outer wall\nM82\nG92 E10\nG3 X2 Y0 I1 J0 E11\nG1 X4 E10\nG1 X6 E10\n"
            )
            g, m = read(f)
            self.assertEqual(m["arcs"], 1)
            self.assertLess(g[0][3][:, 3].min(), -0.98)
            self.assertAlmostEqual(g[0][3][:, 2].max(), 2)

    def test_actual_overlap_and_disconnection(self):
        # Paths share one macro-cell but their weld footprints are disjoint.
        seg = np.array([[0, 0.2, 1, 0.2, 0.2, 0.2]])
        m = build(
            [(1, 0.2, 0.2, seg), (2, 0.4, 0.2, seg + [0, 0.6, 0, 0.6, 0, 0])],
            [0, 0, 0, 1, 1, 0.4],
            sub=20,
        )
        self.assertEqual(len(m["bond"]), 0)
        with self.assertRaisesRegex(ValueError, "Unrestrained"):
            solve(m, select(m, "Z-"), select(m, "Z+"), [0, 0, 1], engine="scipy")

    def test_variable_height(self):
        g, _ = read(EXAMPLE)
        a = g[1][3]
        a[:, 5] = 0.12
        m = build([g[0], (2, 0.32, 0.12, a)], BOX, neck=1.0)
        self.assertEqual(set(m["h"]), {0.2, 0.12})
        self.assertAlmostEqual(m["area"].sum(), 8.0)

    def test_raster_matches_distance(self):
        rng = np.random.default_rng(31)
        seg = rng.uniform(-0.5, 2.5, (43, 6))
        seg[:, 4] = rng.uniform(0.1, 0.5, len(seg))
        y, x = np.indices((20, 24))
        px = np.column_stack(((x.ravel() + 0.5) * 0.1, (y.ravel() + 0.5) * 0.08))
        for row in seg:
            a, b = row[:2], row[2:4]
            v = b - a
            dist = np.linalg.norm(
                px - (a + np.clip((px - a) @ v / (v @ v), 0, 1)[:, None] * v), axis=1
            )
            code, weld = raster(row[None, :], 0, 0, 24, 20, 0.1, 0.08, 1, 0.7)
            np.testing.assert_array_equal(dist <= row[4] / 2, code.ravel() > 0)
            np.testing.assert_array_equal(dist <= 0.7 * row[4] / 2, weld.ravel())


class Events(unittest.TestCase):
    def test_codex_explicit_session_and_no_injection(self):
        session = str(uuid.uuid4())
        ev = {
            "ok": False,
            "job": str(uuid.uuid4()),
            "cases": [dict(case=1, ok=False, detail="UNTRUSTED")],
        }
        cmd = command_for_codex(session, ev)
        self.assertEqual(cmd[-2], session)
        self.assertNotIn("UNTRUSTED", cmd[-1])
        self.assertNotIn("--last", cmd)
        with (
            tempfile.TemporaryDirectory() as d,
            patch("layerfea.shutil.which", return_value="codex"),
            patch("layerfea.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            self.assertTrue(deliver(Path(d), ev, session, None))
            with self.assertRaises(FileExistsError):
                deliver(Path(d), ev, session, None)
            run.assert_called_once()

    def test_failed_codex_delivery_is_inspectable_and_not_repeated(self):
        ev = {"ok": True, "job": str(uuid.uuid4()), "cases": [{"case": 1, "ok": True}]}
        session = str(uuid.uuid4())
        with (
            tempfile.TemporaryDirectory() as d,
            patch("layerfea.shutil.which", return_value="codex"),
            patch("layerfea.subprocess.run") as run,
        ):
            run.return_value = subprocess.CompletedProcess([], 1, stderr=b"simulated CLI error")
            self.assertFalse(deliver(Path(d), ev, session, None))
            status = json.loads((Path(d) / "delivery.json").read_text())
            self.assertEqual(status["state"], "failed")
            self.assertEqual(status["diagnostic"], "simulated CLI error")
            self.assertEqual(run.call_args.args[0][-2:], [session, "-"])
            self.assertIn(ev["job"], run.call_args.kwargs["input"].decode())
            with self.assertRaises(FileExistsError):
                deliver(Path(d), ev, session, None)
            run.assert_called_once()

    def test_success_and_failure_callback(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cb = d / "receive.py"
            cb.write_text(
                "import sys,json,pathlib\np=pathlib.Path(sys.argv[1])\nwith (p.parent/'got').open('a') as f:f.write(str(json.loads(p.read_text(encoding='utf8'))['ok']))\n"
            )
            for case, success in ((EXAMPLE, True), (d / "missing", False)):
                out = d / str(success)
                p = subprocess.run(
                    [
                        sys.executable,
                        str(BASE / "layerfea.py"),
                        "solve",
                        str(case),
                        "--fix",
                        "Z-",
                        "--load",
                        "Z+",
                        "--force",
                        "0",
                        "0",
                        "1",
                        "--engine",
                        "scipy",
                        "-o",
                        str(out),
                        "--on-complete",
                        sys.executable,
                        str(cb),
                    ],
                    capture_output=True,
                    creationflags=HIDDEN,
                )
                self.assertEqual(p.returncode, int(not success), p.stderr)
                self.assertEqual((out / "got").read_text(), str(success))
                self.assertEqual(json.loads(p.stdout)["ok"], success)


if __name__ == "__main__":
    unittest.main()
