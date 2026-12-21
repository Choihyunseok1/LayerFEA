"""Static load directions, prescribed snap travel and joint screening."""

import numpy as np

from fem import Material, response, unit_fields


def direction_peak(matrix):
    """Right singular vector for the largest normalized traction over all locations."""
    norm, idx, direction = -1.0, None, None
    for a in range(0, len(matrix), 8192):
        arr = matrix[a : a + 8192]
        values, vectors = np.linalg.eigh(arr.transpose(0, 2, 1) @ arr)
        j = values[:, -1].argmax()
        if values[j, -1] > norm:
            norm, idx, direction = values[j, -1], a + j, vectors[j, :, -1]
    return float(np.sqrt(max(norm, 0))), idx, direction


def weakest(m, basis, mat, pattern):
    """Search the whole unit sphere for each road/interface, including peeling.

    pattern maps one XYZ vector to the forces at all patches. Both vector signs are
    possible, so the maximizing bond normal can always be made tensile.
    """
    H = basis["U"] @ pattern
    h = H.reshape(-1, 3, 3)
    lo, hi = m["bond"].T
    T = (h[hi] - h[lo]) * np.array([mat.kt / mat.shear, mat.kt / mat.shear, mat.kn / mat.tensile])[
        None, :, None
    ]
    val, where, d = direction_peak(T)
    if where is not None and T[where, 2] @ d < 0:
        d = -d
    mode = "interface"
    from fem import stiffness, strain_matrix

    C = stiffness(mat)
    for height in np.unique(m["h"]):
        ids = np.flatnonzero(m["h"] == height)
        B = strain_matrix(np.zeros(3), [*m["size"], height])
        for a in range(0, len(ids), 8192):
            ii = ids[a : a + 8192]
            strain = B @ h[m["t"][ii]].reshape(-1, 24, 3)
            frac = m["frac"][ii]
            D = ((frac / frac.sum(1, keepdims=True)) @ C.reshape(8, -1)).reshape(-1, 6, 6)
            x, y, z, xy, yz, xz = (D @ strain).transpose(1, 0, 2)
            vm = (
                np.stack(
                    (
                        (x - y) / np.sqrt(2),
                        (y - z) / np.sqrt(2),
                        (z - x) / np.sqrt(2),
                        np.sqrt(3) * xy,
                        np.sqrt(3) * yz,
                        np.sqrt(3) * xz,
                    ),
                    axis=1,
                )
                / mat.bulk
            )
            value, j, vec = direction_peak(vm)
            if value > val:
                val, where, d, mode = value, int(ii[j]), vec, "bulk"
    if d is None:
        raise ValueError("No active load direction")
    return d, mode, val


def snap_scale(m, basis, coef, travel, probe=None):
    """Linear force to reach projected displacement at a hook or the load patch.

    A probe is essential for buttons where the user presses away from the shoulder.
    Only the displacement at the selected location is prescribed in the mean.
    """
    if travel <= 0 or not np.isfinite(travel):
        raise ValueError("Snap travel must be positive in mm")
    f = np.asarray(coef, float).reshape(-1, 3)
    active = np.flatnonzero(np.linalg.norm(f, axis=1))
    if len(active) != 1:
        raise ValueError("Snap travel needs one active press patch")
    j = active[0]
    load = float(np.linalg.norm(f[j]))
    v = f[j] / load
    u = (basis["U"] @ f.ravel()).reshape(-1, 3)
    quads = m["q"][basis["patches"][j] if probe is None else probe]
    if len(quads) == 0:
        raise ValueError("Empty snap travel probe")
    points = m["p"][quads]
    areas = np.linalg.norm(
        np.cross(points[:, 1] - points[:, 0], points[:, 3] - points[:, 0]), axis=1
    )
    disp = float(np.average(u[quads].mean(1) @ v, weights=areas))
    if disp <= 1e-12:
        raise ValueError("Probe did not move in the press direction")
    return f * travel / disp, dict(
        travel_mm=float(travel),
        press_N=float(load * travel / disp),
        probe="hook" if probe is not None else "press patch",
        linear_only=True,
    )


def evaluate(m, basis, loads, mat=Material(), travel=None, probe=None, scan=True):
    f = np.asarray(loads, float).reshape(-1, 3)
    snap = None
    if travel is not None:
        f, snap = snap_scale(m, basis, f, travel, probe)
    fields, metrics = response(m, basis, f, mat)
    metrics["snap"] = snap
    fields["load_masks"] = np.array(basis["patches"])
    if snap:
        snap["max_displacement_mm"] = metrics["max_displacement_mm"]
        snap["peak_index"] = max(
            metrics["bulk_max_index"], (metrics["interface"] or {}).get("max_index", 0)
        )
        snap["peak_tensile_strain_pct"] = float(
            max(0, principal_strain(m, fields["u"]).max()) * 100
        )
    if scan:
        # A common axis with signed force magnitudes supports pull, twist and balanced couples.
        k = np.linalg.norm(f, axis=1).argmax()
        axis = f[k] / np.linalg.norm(f[k])
        weights = f @ axis
        if not np.allclose(weights[:, None] * axis, f):
            raise ValueError("For a direction sweep, use collinear forces")
        P = np.kron(weights[:, None], np.eye(3))
        d, mode, index = weakest(m, basis, mat, P)
        if mode == "bulk" and d @ axis < 0:
            d = -d
        peak, detail = response(m, basis, P @ d, mat)
        reverse, back = response(m, basis, -f, mat)
        observed = max(detail["bulk_max_index"], (detail["interface"] or {}).get("max_index", 0))
        if not np.isclose(index, observed, rtol=1e-6, atol=1e-8):
            raise RuntimeError("Envelope replay failed")
        metrics["weak_direction"] = dict(
            direction_xyz=d.tolist(),
            governing=mode,
            peak_index=index,
            comparison="Equal magnitude load at same patch",
            case=detail,
        )
        metrics["reverse"] = back
        for prefix, alt in [("weak_", peak), ("reverse_", reverse)]:
            fields.update(
                {prefix + k: alt[k] for k in ("ratio", "u", "vm", "bulk_ratio", "normal", "shear")}
            )
    return fields, metrics


def principal_strain(m, u):
    from fem import strain_matrix

    out = np.zeros(len(m["t"]))
    for h in np.unique(m["h"]):
        ix = np.flatnonzero(m["h"] == h)
        B = strain_matrix(np.zeros(3), [*m["size"], h])
        e = u[m["t"][ix]].reshape(-1, 24) @ B.T
        x, y, z, xy, yz, xz = e.T
        tensor = np.stack([x, xy / 2, xz / 2, xy / 2, y, yz / 2, xz / 2, yz / 2, z], 1).reshape(
            -1, 3, 3
        )
        out[ix] = np.linalg.eigvalsh(tensor)[:, -1]
    return out


def annotate(m, fields, report, root=None):
    """Context for point peaks. Never discard peaks at a load or clamp."""
    pts = m["p"]
    fixed = pts[np.unique(m["q"][fields["fixed"]])]
    loaded = pts[np.unique(m["q"][fields["loaded"]])]
    contact = pts[m["bond"][:, 0]]
    centers = pts[m["t"]].mean(1)
    if root is not None:
        lo, hi = np.asarray(root, float).reshape(2, 3)
        solids = np.all((centers >= lo) & (centers <= hi), axis=1)
        joints = np.all((contact >= lo) & (contact <= hi), axis=1)
        if not solids.any():
            raise ValueError("Root box contains no element centers")
    for label, case in [
        ("", report),
        ("reverse_", report.get("reverse")),
        ("weak_", report.get("weak_direction", {}).get("case")),
    ]:
        if case is None:
            continue
        ratio = fields[label + "ratio"]
        if root is not None:
            case["root"] = {
                "bounds_mm": list(root),
                "elements": int(solids.sum()),
                "bulk_vm_MPa": float(fields[label + "vm"][solids].max()),
                "peak_bond_index": float(ratio[joints].max()) if joints.any() else None,
            }
        if len(ratio):
            near = case["interface"]
            j = ratio.argmax()
            near["over_limit_area_mm2"] = float(m["area"][ratio >= 1].sum())
            near["fixture_distance_mm"] = float(np.linalg.norm(fixed - contact[j], axis=1).min())
            near["load_distance_mm"] = float(np.linalg.norm(loaded - contact[j], axis=1).min())
            near["near_constraints"] = bool(
                min(near["fixture_distance_mm"], near["load_distance_mm"]) <= max(m["size"])
            )
            near["very_small_sample"] = bool(m["area"][j] < 0.01 * np.prod(m["size"]))
    return report


def analyze(
    m,
    fixed,
    loaded,
    force,
    mat=Material(),
    engine="auto",
    travel=None,
    probe=None,
    scan=True,
    opposite=None,
    root=None,
):
    patches = [loaded]
    loads = [force]
    if opposite is not None:
        if travel is not None:
            raise ValueError("Use a single press for snap travel")
        if (loaded & opposite).any():
            raise ValueError("Couple patches must not overlap")
        patches.append(opposite)
        loads.append(-np.array(force))
    fields, report = evaluate(
        m, unit_fields(m, fixed, patches, mat, engine), loads, mat, travel, probe, scan
    )
    if opposite is not None:

        def center(mask):
            x = m["p"][m["q"][mask]]
            a = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 3] - x[:, 0]), axis=1)
            return np.average(x.mean(1), axis=0, weights=a)

        report["couple_Nmm"] = np.cross(center(loaded) - center(opposite), force).tolist()
    return fields, annotate(m, fields, report, root)
