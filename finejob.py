"""One full-grid analysis from G-code through a verified, offline 3D scene."""

import numpy as np
from fineaxes import axes, transverse
from finegrid import discretize
from finecheck import connectivity, audit
from finefields import atlas, export
from finesolve import System
from multibuild import pack
from layerfea import atomic
from fem import Material


def run(job, root):
    import gc

    spec = job["spec"]
    cases = spec["cases"]
    if not 1 <= len(cases) <= 30:
        raise ValueError("Expected 1..30 load cases")
    mat = Material(**spec.get("material", {}))
    mat.validate()
    bc = {k: spec[k] for k in ("fix", "loads", "cases")}
    if not bc["fix"] or not bc["loads"]:
        raise ValueError("Specify fixtures and load regions")
    for patch in bc["fix"] + bc["loads"]:
        if patch.get("side") in ("Z-", "Z+") and patch.get("box") is None:
            continue
        box = np.asarray(patch["box"], float)
        if box.shape != (6,) or not np.isfinite(box).all() or np.any(box[:3] > box[3:]):
            raise ValueError("Invalid bed box")
    for name, forces in cases.items():
        if (
            not name.isidentifier()
            or name.casefold() in ("mg", "aux", "prn", "con", "nul")
            or "_basis" in name
            or len(name) > 48
        ):
            raise ValueError("Use short unique identifiers as case names")
        f = np.asarray(forces, float)
        if f.shape != (len(bc["loads"]), 3) or not np.isfinite(f).all() or not f.any():
            raise ValueError("Expected finite patch forces")
        if job["sweep"]:
            axes(f)
    if len(set(k.casefold() for k in cases)) != len(cases):
        raise ValueError("Duplicate names")
    model = root / "grid"
    grid = discretize(job["input"], model, job["plate"], job["object_id"], job["pitch"], job["sub"])
    for patch in bc["loads"]:
        if patch.get("box") is None:
            z = 0.0 if patch["side"] == "Z-" else grid["size"][2] * grid["shape"][2]
            patch["box"] = [-1e6, -1e6, z, 1e6, 1e6, z]
    atomic(model / "cases.json", bc)
    pack(model, mat)
    components = connectivity(model)
    if components["free_columns"]:
        raise ValueError("Unrestrained component in print")
    atomic(model / "connectivity.json", components)
    solver = System(model)
    for name in cases:
        solver.solve(name)
    cp = solver.cp
    del solver
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    if job["sweep"]:
        transverse(model)
    atlas(model, root)
    records = []
    for i, (name, force) in enumerate(cases.items(), 1):
        audit(model, name, force)
        if job["sweep"]:
            frame, w = axes(force)
            for j in (1, 2):
                audit(model, name + "_basis" + str(j), w[:, None] * frame[j])
        result = export(model, name, root / (name + "-1"))
        critical = result["peak_xyz_mm"][2]
        peak = round(critical[2] / grid["size"][2])
        s = dict(
            case=i,
            ok=True,
            layers=grid["shape"][2],
            pitch_mm=grid["pitch"],
            weld_width_fraction=1.0,
            bond_peak=result["maxima"][2],
            bond_p99=result["interface_area_p99"],
            critical_xyz_mm=critical,
            critical_layers=[peak, peak + 1] if peak else None,
            max_opening_MPa=result["maxima"][3],
            max_shear_MPa=result["maxima"][4],
            deflection_mm=result["maxima"][1],
            von_mises_max_MPa=result["maxima"][0],
            material_sf_min=result["safety_factor"]["material_min"],
            interface_sf_min=result["safety_factor"]["interface_min"],
            combined_sf_min=result["safety_factor"]["combined_min"],
            critical_tributary_mm2=result["critical_tributary_mm2"],
            reaction_N=result["checks"][0]["reaction_N"],
        )
        if job["sweep"]:
            export(model, name, root / (name + "-2"), "reverse")
            weak = export(model, name, root / (name + "-3"), "weak")
            s.update(
                weakest_index=weak["peak_index"], weakest_load_xyz=weak["pattern"]["direction_xyz"]
            )
        records.append(s)
    return records
