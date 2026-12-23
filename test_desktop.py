"""Slice dispatch, combined safety data, and opt-in precision regressions."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np

from overview import envelope
from slice_input import inspect_slice

SAMPLES = Path(__file__).resolve().parent / "samples"
HORN = SAMPLES / "MG90S_Adapter_Lip_P2S.gcode.3mf"


class DesktopTests(unittest.TestCase):
    def test_bambu_samples(self):
        for name, n, ids in [
            (HORN.name, 94, [108]),
            ("RC40_Snap_123_P1S.gcode.3mf", 53, range(100, 112)),
            ("RC_Bison_Glass_P1S_v1.gcode.3mf", 29, [47, 48]),
        ]:
            with self.subTest(name=name):
                part = inspect_slice(SAMPLES / name)
                self.assertEqual(part.plates, [1])
                self.assertEqual(part.layers, n)
                self.assertEqual(list(part.objects), list(map(str, ids)))

    def test_plate_selection_and_bad_checksum(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "샘플 선택.3mf"
            with ZipFile(path, "w") as archive:
                archive.writestr("3D/3dmodel.model", b"")
            with self.assertRaisesRegex(ValueError, "출력 경로"):
                inspect_slice(path)
            with ZipFile(path, "a") as archive:
                for i in (5, 2):
                    archive.writestr(
                        f"Metadata/plate_{i}.gcode",
                        f"; FEATURE: Wall\n; Z_HEIGHT: 0.2\n; OBJECT_ID: {i}\r\n",
                    )
            self.assertEqual(inspect_slice(path).plates, [2, 5])
            self.assertEqual(inspect_slice(path).plate, 2)
            self.assertIn("5", inspect_slice(path, 5).objects)
            with self.assertRaises(ValueError):
                inspect_slice(path, 3)
            with ZipFile(path, "a") as archive:
                archive.writestr("Metadata/plate_5.gcode.md5", "invalid")
            with self.assertRaisesRegex(ValueError, "체크섬"):
                inspect_slice(path, 5)

    def test_envelope_keeps_worst_case_at_each_cell(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            grid = dict(
                source={"sha256": "a"}, size=[1, 1, 1], shape=[2, 1, 1], elements=2
            )
            (root / "surface.json").write_text(json.dumps(grid), encoding="utf8")
            paths = []
            for i, values in enumerate(([1, 4], [3, 2])):
                path = root / str(i) / "result.json"
                path.parent.mkdir()
                arr = np.tile(np.array(values, dtype="f"), (5, 1))
                np.save(path.with_name("surface_fields.npy"), arr)
                report = dict(
                    source="a",
                    size=grid["size"],
                    shape=grid["shape"],
                    loads_N=[[1, 0, 0]],
                    maxima=arr.max(1).tolist(),
                    peak_xyz_mm=[[i, 0, 0]] * 5,
                    checks=[
                        dict(
                            converged=True,
                            verified=True,
                            cpu=dict(relative_residual=1e-7),
                        )
                    ],
                )
                path.write_text(json.dumps(report), encoding="utf8")
                paths.append(path)
            _, meta, arr = envelope(paths)
            np.testing.assert_array_equal(arr, np.tile([3, 4], (5, 1)))
            self.assertEqual(meta["peak_xyz_mm"][0], [0, 0, 0])
            for bad in (dict(source="other"), dict(checks=[]), dict(maxima=[2] * 5)):
                paths[1].write_text(json.dumps(dict(report, **bad)), encoding="utf8")
                with self.assertRaises(ValueError):
                    envelope(paths)

    def test_release_never_creates_exact_worker_by_default(self):
        from realtime_viewer import Window

        window = Mock()
        window.field.currentIndex.return_value = 8
        window.axis.currentIndex.return_value = 5
        window.mult.value.return_value = 2
        window.precision.isChecked.return_value = False
        window.serial = 42
        with patch(
            "fine_worker.FullWorker", side_effect=AssertionError("implicit exact solve")
        ):
            Window.apply_at(window, [1, 2, 3], 12)
        window.queue_frame.assert_called_once()
        np.testing.assert_array_equal(window.mark[2], [0, 1, 0])
        Window.completed(window, 42, None)
        window.precision.isChecked.return_value = True
        Window.completed(window, 41, None)
        window.install_result.assert_not_called()

    @unittest.skipUnless(os.environ.get("LAYERFEA_GPU_TEST") == "1", "requires CUDA")
    def test_quick_scan_preserves_layers_and_skips_exact_solver(self):
        from quick_slice import run

        spec = dict(
            fix=[dict(box=[-1e6, -1e6, 0, 1e6, 1e6, 0])], cases={"load": [[0, 0, -1]]}
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("finesolve.System.solve", side_effect=AssertionError),
            patch("finecheck.audit", side_effect=AssertionError),
        ):
            root = Path(folder) / "scan"
            info = run(HORN, spec, root, object_id="108")
            self.assertEqual(info["shape"][2], 94)
            self.assertFalse(info["verified"])
            self.assertEqual(len(info["locations"]), 6)
            self.assertEqual(len(info["axes"]), 6)
            _, meta, arr = envelope([root / "overview" / "result.json"])
            np.testing.assert_allclose(arr.max(1), meta["maxima"])
            self.assertTrue(meta["approximate"])
            self.assertGreater(arr[2].max(), 0)
            del arr
