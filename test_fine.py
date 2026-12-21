"""Uniform-grid regressions. Set LAYERFEA_GPU_TEST=1 to exercise CUDA and the offline renderer."""

import gc
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from finegrid import discretize, blocks
from multibuild import pack
from multilevel import operators, PACK
from finecheck import connectivity, audit
from fineaxes import axes
from finefields import atlas, export
from layerfea import atomic
from finesolve import System

SAMPLE = Path(__file__).parent / "coupon.gcode"


class FullModel(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.addCleanup(gc.collect)
        self.p = p = Path(d.name)
        self.grid = discretize(SAMPLE, p)
        self.forces = [[1.0, 2.0, -3.0]]
        atomic(
            p / "cases.json",
            dict(
                fix=[dict(box=[-1, -1, 0, 5, 3, 0])],
                loads=[dict(side="Z+", box=[-1, -1, 0.6, 5, 3, 0.6])],
                cases=dict(shear=self.forces),
            ),
        )
        self.desc = pack(p, stop=12)

    def test_coverage(self):
        p = self.p
        g = self.grid
        self.assertEqual(g["shape"][2], 3)
        self.assertTrue(max(g["size"][:2]) <= 0.32)
        self.assertEqual(g["size"][2], 0.2)
        self.assertEqual(connectivity(p), dict(components=1, held=1, free_columns=0))
        atlas(p, p)
        with np.load(p / "surface.npz") as data:
            self.assertEqual(len(np.unique(data["address"])), g["elements"])
            self.assertEqual(data["counts"].tolist(), [4, 4, 4])
            nx = g["shape"][0]
            for k, e, j, b in blocks(p):
                y, x = np.divmod(b["cells"], nx)
                tile = data["table"][k, x // 8 + (y // 8) * ((nx + 7) // 8)]
                np.testing.assert_array_equal(data["address"][e], tile * 64 + (y % 8) * 8 + x % 8)
                self.assertTrue((b["hist"].sum(1) <= 64).all())

    def test_aggregate_energy(self):
        p = self.p / "mg"
        G, H, T, K = operators(self.grid["size"])
        rng = np.random.default_rng(7)
        sizes = self.desc["levels"]
        for i in range(len(sizes) - 1):
            x = rng.normal(size=(sizes[i + 1][1], 3))
            cells = np.load(p / str(i + 1) / "cells.npy")
            a = np.load(p / str(i + 1) / "K.npy")

            def energy(v, raw, i):
                modes = (v.reshape(-1, 24) @ G.T) / 2**i
                h = np.zeros((len(raw), 18, 18))
                h[:, PACK[0], PACK[1]] = raw
                h[:, PACK[1], PACK[0]] = raw
                return np.einsum("ij,ijk,ik->", modes, h, modes)

            E = energy(x[cells], a, i + 1)
            ids = np.load(p / str(i) / "ids.npy")
            if i == 0:
                ids = np.repeat(ids, 2) + np.tile([0, 9], len(ids))
            coord = (ids & 31)[:, None] // [1, 3, 9] % 3 * 0.5
            bits = np.arange(8)[:, None] // [1, 2, 4] % 2
            weights = (1 - np.abs(coord[:, None, :] - bits)).prod(2)
            fine = np.einsum("ij,ijk->ik", weights, x[cells[ids >> 5]])
            prev = np.load(p / str(i) / "cells.npy")
            if i == 0:
                prev = np.column_stack((prev * 2, prev * 2 + 1))
                raw = np.load(p / "hist.npy") @ H[:, PACK[0], PACK[1]] / 64
            else:
                raw = np.load(p / str(i) / "K.npy")
            self.assertAlmostEqual(E / energy(fine[prev], raw, i), 1.0, places=6)

    def test_basis(self):
        frame, w = axes([[1.0, -2.0, 0.0], [-2.0, 4.0, 0.0]])
        np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(w[:, None] * frame[0], [[1, -2, 0], [-2, 4, 0]])
        with self.assertRaises(ValueError):
            axes([[1, 0, 0], [0, 0, 1]])

    @unittest.skipUnless(os.environ.get("LAYERFEA_GPU_TEST") == "1", "requires CUDA and OpenGL")
    def test_direct_reference(self):
        p = self.p
        g = self.grid
        s = System(p)
        s.solve("shear", tol=1e-6, limit=1200)
        q = p / "mg"
        ids = np.load(q / "0/cells.npy")
        nd = g["nodes"] * 3
        K = operators(g["size"])[3]
        ae = (np.load(q / "hist.npy") @ K.reshape(8, -1)) / 64
        dof = (3 * np.column_stack([ids * 2, ids * 2 + 1])[:, :, None] + np.arange(3)).reshape(
            -1, 24
        )
        A = coo_matrix(
            (ae.ravel(), (np.repeat(dof, 24, axis=1).ravel(), np.tile(dof, (1, 24)).ravel())),
            shape=(nd, nd),
        ).tocsr()
        ln = np.load(q / "links.npy")
        good = ln >= 0
        ii = (np.where(good)[0][:, None] * 6 + np.arange(3)).ravel()
        jj = (ln[good, None] * 6 + 3 + np.arange(3)).ravel()
        kk = (np.load(q / "areas.npy")[good, None] * np.array([5500.0, 5500.0, 15000.0])).ravel()
        A += coo_matrix(
            (np.r_[kk, kk, -kk, -kk], (np.r_[ii, jj, ii, jj], np.r_[ii, jj, jj, ii])), shape=A.shape
        )
        free = ~np.repeat(np.load(q / "0/fixed.npy").ravel().astype(bool), 3)
        b = s.cp.zeros(nd, "d")
        s.force("shear", b)
        b = b.get()
        u = np.load(p / "shear/solution.npy").ravel()
        ref = spsolve(A[free][:, free], b[free])
        self.assertLess(np.linalg.norm(u[free] - ref) / np.linalg.norm(ref), 1.0e-6)
        self.assertLess(audit(p, "shear", self.forces)["relative_residual"], 1.0e-6)
        atlas(p, p)
        export(p, "shear", p / "test")
        from roadview import snapshot
        from PIL import Image

        snapshot(p / "test/result.json", p / "image.png", width=380, height=250)
        with Image.open(p / "image.png") as img:
            self.assertGreater(np.std(np.asarray(img)[:, :, 1]), 15)
