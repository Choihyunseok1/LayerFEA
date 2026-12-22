"""LayerFEA — Bambu Studio text toolpaths to a print-oriented linear FEA model."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "4")


def atomic(path, record):
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(record, stream, allow_nan=False, ensure_ascii=False, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def write_interfaces(folder, m, r):
    # Keep the location, peak, and area-weighted tail together for mesh sensitivity checks.
    import csv

    import numpy as np

    from fem import weighted

    with NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", dir=folder, delete=False
    ) as f:
        table = csv.writer(f)
        table.writerow(
            [
                "lower_layer",
                "upper_layer",
                "z_mm",
                "overlap_mm2",
                "opening_peak_MPa",
                "shear_peak_MPa",
                "max_index",
                "p99_index",
                "peak_x_mm",
                "peak_y_mm",
                "peak_tributary_mm2",
            ]
        )
        if len(m["pairs"]):
            ends = np.r_[0, np.flatnonzero(np.diff(m["pairs"][:, 0])) + 1, len(m["pairs"])]
            for a, b in zip(ends, ends[1:]):
                section = slice(a, b)
                i = a + r["ratio"][section].argmax()
                x, y, z = m["p"][m["bond"][i, 0]]
                table.writerow(
                    [
                        *m["pairs"][i],
                        z,
                        m["area"][section].sum(),
                        max(0.0, r["normal"][section].max()),
                        r["shear"][section].max(),
                        r["ratio"][i],
                        weighted(r["ratio"][section], m["area"][section]),
                        x,
                        y,
                        m["area"][i],
                    ]
                )
    os.replace(f.name, folder / "interfaces.csv")


def calculate(options, folder):
    import numpy as np

    from fem import Material
    from mesh import build, select
    from modes import analyze
    from paths import read

    start = time.monotonic()
    src = Path(options["input"])
    if not src.is_file():
        raise FileNotFoundError(src)
    mat = Material(**options.get("material", {}))
    mat.validate()
    b = options.get("bounds")
    layers, meta = read(src, options.get("plate", 1), options.get("object_id"), b)
    pitch = options.get("pitch", 1.0)
    sub = options.get("sub", 10)
    neck = options.get("neck", 1.0)
    m = build(layers, b, pitch, sub, neck)
    from mesh import surface_patch

    fixed = np.logical_or.reduce(
        [
            surface_patch(m, s, options["fixture_patch"])
            if options.get("fixture_patch")
            else select(m, s)
            for s in options["fix"]
        ]
    )
    loaded = select(m, options["load"])
    if options.get("patch"):
        loaded = surface_patch(m, options["load"], options["patch"])
    probe = (
        surface_patch(m, options.get("probe_side") or options["load"], options["probe"])
        if options.get("probe")
        else None
    )
    if probe is not None and not options.get("travel"):
        raise ValueError("Specify travel when using a probe")
    opposite = (
        surface_patch(m, options["load"], options["opposite"]) if options.get("opposite") else None
    )
    fields, summary = analyze(
        m,
        fixed,
        loaded,
        options["force"],
        mat,
        options.get("engine", "auto"),
        options.get("travel"),
        probe,
        options.get("sweep", True),
        opposite,
        options.get("root"),
    )
    if probe is not None:
        fields["probe"] = probe
    summary.update(
        source=meta,
        material=asdict(mat),
        options={k: v for k, v in options.items() if k != "input"},
        normal_axis="bed Z",
        sub=sub,
        neck=neck,
        pitch=pitch,
        overlap_model="nominal footprint" if neck == 1 else "user-specified contact width fraction",
        min_sampled_width_mm=float(min(s[:, 4].min() for _, _, _, s in layers)),
        samples_xy_mm=(m["size"] / sub).tolist(),
        assumptions=[
            "Linear elasticity, layerwise HEX8, eight planar path directions.",
            "Area-weighted subcell material. Adjacent cells can bridge unresolved gaps.",
            "Contact depends on nominal bead width and assumed weld ratio. Support removed.",
            "Bond index uses tensile opening and shear. No propagation, fatigue or thermal history.",
            "Uncalibrated inputs unless validated by the operator. Screening only.",
        ],
        elapsed_seconds=round(time.monotonic() - start, 3),
    )
    folder.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="wb", dir=folder, delete=False) as stream:
        np.savez_compressed(stream, **m, **fields)
    os.replace(stream.name, folder / "fields.npz")
    write_interfaces(folder, m, fields)
    atomic(folder / "result.json", summary)
    return summary


def compact(result):
    i = result["interface"]
    return dict(
        layers=result["layers"],
        pitch_mm=float(result["pitch"]),
        weakest_load_xyz=(result.get("weak_direction") or {}).get("direction_xyz"),
        weakest_index=(result.get("weak_direction") or {}).get("peak_index"),
        snap_force_N=(result.get("snap") or {}).get("press_N"),
        weld_width_fraction=float(result["neck"]),
        max_shear_MPa=round(i["max_shear_MPa"], 5) if i else None,
        max_opening_MPa=round(i["max_opening_MPa"], 5) if i else None,
        critical_xyz_mm=[round(x, 4) for x in i["critical_xyz_mm"]] if i else None,
        critical_tributary_mm2=round(i["critical_tributary_mm2"], 7) if i else None,
        deflection_mm=round(result["max_displacement_mm"], 6),
        von_mises_max_MPa=result["bulk_vm_peak_MPa"],
        material_sf_min=result["safety_factor"]["material_min"],
        interface_sf_min=result["safety_factor"]["interface_min"],
        combined_sf_min=result["safety_factor"]["combined_min"],
        reaction_N=[round(x, 6) for x in result["reaction_N"]],
        bond_peak=round(i["max_index"], 5) if i else None,
        bond_p99=round(i["area_p99_index"], 5) if i else None,
        critical_layers=i["critical_layers"] if i else None,
    )


def worker(args):
    root = Path(args.directory)
    records = []
    failed = False
    for i, case in enumerate(json.loads((root / "inputs.json").read_text(encoding="utf8"))):
        out = root if args.single else root / f"case-{i + 1:02}"
        try:
            if case.get("analysis") == "full-grid":
                from finejob import run

                records.extend(run(case, out))
                continue
            result = calculate(case, out)
            records.append(dict(case=i + 1, ok=True, **compact(result)))
        except Exception as exc:
            failed = True
            records.append(
                dict(case=i + 1, ok=False, error=type(exc).__name__, detail=str(exc)[:600])
            )
    atomic(root / "outcome.json", dict(ok=not failed, cases=records))
    return int(failed)


def command_for_codex(session, event):
    # Do not paste input paths, error text, G-code or any job-supplied strings into prompts.
    reports = [
        {
            k: c[k]
            for k in (
                "case",
                "ok",
                "layers",
                "pitch_mm",
                "weld_width_fraction",
                "weakest_load_xyz",
                "weakest_index",
                "snap_force_N",
                "max_shear_MPa",
                "max_opening_MPa",
                "critical_xyz_mm",
                "critical_tributary_mm2",
                "deflection_mm",
                "von_mises_max_MPa",
                "material_sf_min",
                "interface_sf_min",
                "combined_sf_min",
                "reaction_N",
                "bond_peak",
                "bond_p99",
                "critical_layers",
            )
            if k in c
        }
        for c in event.get("cases", [])
    ]
    msg = (
        "LayerFEA 작업이 종료되었습니다. 아래 계산 결과를 한 번만 한국어로 간단히 알려주세요. "
        "도구 호출, 재실행, 대기 없이 끝내세요. weld_width_fraction은 압출선 폭 중 접합된다고 가정한 비율입니다. bond_peak와 bond_p99는 가정한 강도 대비 "
        "층간 지수의 최대와 면적 가중 99백분위입니다. 최대 von Mises 응력(MPa)과 재료·층간·통합 최소 안전율도 알려주세요. 물리 시험 결과가 아닙니다. "
        + json.dumps(
            dict(job=str(uuid.UUID(event["job"])), ok=event["ok"], cases=reports), allow_nan=False
        )
    )
    return ["codex", "exec", "resume", "--skip-git-repo-check", str(uuid.UUID(session)), msg]


def deliver(folder, event, session, handler):
    if not session and not handler:
        return True
    # One sender per job, even if the supervisor is invoked again. Never retry on a timer.
    with (folder / "delivery.json").open("x", encoding="utf8") as f:
        json.dump({"state": "started"}, f)
    args = command_for_codex(session, event) if session else [*handler, str(folder / "event.json")]
    try:
        executable = shutil.which(args[0])
        if not executable:
            raise FileNotFoundError(args[0])
        args[0] = executable
        if os.name == "nt" and executable.lower().endswith((".cmd", ".bat")):
            raise ValueError(
                "Use a native executable or a Python script via python, not a shell wrapper."
            )
        completed = subprocess.run(
            [*args[:-1], "-"] if session else args,
            input=args[-1].encode("utf8") if session else None,
            stdin=None if session else subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=HIDDEN,
            timeout=600,
            check=False,
        )
        rc = completed.returncode
        status = dict(state="delivered" if rc == 0 else "failed", exit_code=rc)
        if rc:
            status["diagnostic"] = (completed.stderr or b"").decode("utf8", "replace")[-1000:]
    except Exception as exc:
        status = dict(state="failed", error=type(exc).__name__, detail=str(exc)[:300])
    atomic(folder / "delivery.json", status)
    return status["state"] == "delivered"


def supervise(args):
    folder = Path(args.directory)
    desc = json.loads((folder / "job.json").read_text(encoding="utf8"))
    # Block in the OS until the numerical process exits. This also captures native solver crashes.
    cmd = [sys.executable, str(HERE / "layerfea.py"), "_worker", str(folder)]
    if desc["single"]:
        cmd += ["--single"]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=HIDDEN,
        )
        if not (folder / "outcome.json").exists():
            raise RuntimeError(
                f"Worker exited {proc.returncode}. " + proc.stderr.decode("utf8", "replace")[-500:]
            )
        event = json.loads((folder / "outcome.json").read_text(encoding="utf8"))
        event["ok"] = event["ok"] and proc.returncode == 0
    except Exception as exc:
        event = dict(ok=False, cases=[], detail=str(exc)[:700])
    event.update(job=desc["job"], type="layerfea.finished")
    atomic(folder / "event.json", event)
    (folder / "outcome.json").unlink(missing_ok=True)
    sent = deliver(folder, event, args.notify_codex, args.on_complete)
    if sys.stdout is not None:
        print(json.dumps(event, ensure_ascii=True), flush=True)
    return 2 if not sent else int(not event["ok"])


def launch(args):
    if args.notify_codex:
        if args.notify_codex == "current":
            args.notify_codex = os.environ.get("CODEX_THREAD_ID", "")
        args.notify_codex = str(uuid.UUID(args.notify_codex))
        if not shutil.which("codex"):
            raise ValueError("Codex CLI is missing")
    if args.on_complete is not None and not args.on_complete:
        raise ValueError("Missing callback executable")
    if args.action == "full":
        cases = [
            dict(
                analysis="full-grid",
                input=str(Path(args.input).resolve()),
                spec=json.loads(Path(args.spec).read_text(encoding="utf-8-sig")),
                plate=args.plate,
                object_id=args.object_id,
                pitch=args.pitch,
                sub=args.sub,
                sweep=not args.no_sweep,
            )
        ]
    elif args.action == "batch":
        src = Path(args.input).resolve()
        cases = json.loads(src.read_text(encoding="utf-8-sig"))
        if not isinstance(cases, list) or not 1 <= len(cases) <= 30:
            raise ValueError("Provide a JSON array of 1..30 jobs")
        for c in cases:
            c["input"] = str((src.parent / c["input"]).resolve())
    else:
        case = {
            k: getattr(args, k)
            for k in (
                "input",
                "plate",
                "object_id",
                "bounds",
                "pitch",
                "sub",
                "neck",
                "fix",
                "fixture_patch",
                "probe",
                "probe_side",
                "travel",
                "sweep",
                "opposite",
                "root",
                "load",
                "patch",
                "force",
                "engine",
            )
        }
        case["input"] = str(Path(case["input"]).resolve())
        case["material"] = {
            k: getattr(args, k)
            for k in ("modulus", "poisson", "along", "kn", "kt", "tensile", "shear", "bulk")
        }
        cases = [case]
    job = str(uuid.uuid4())
    folder = Path(args.output or ("LayerFEA-" + job[:8])).resolve()
    folder.mkdir(exist_ok=False, parents=True)
    atomic(folder / "inputs.json", cases)
    atomic(folder / "job.json", {"job": job, "single": args.action in ("solve", "full")})
    args.directory = str(folder)
    if not args.background:
        return supervise(args)
    cmd = [sys.executable, str(HERE / "layerfea.py"), "_supervise", str(folder)]
    if args.notify_codex:
        cmd += ["--notify-codex", args.notify_codex]
    if args.on_complete:
        cmd += ["--on-complete", *args.on_complete]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=HIDDEN | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        start_new_session=os.name != "nt",
    )
    print(json.dumps(dict(job=job, pid=proc.pid, event=str(folder / "event.json"))))
    return 0


def callbacks(p):
    g = p.add_mutually_exclusive_group()
    g.add_argument(
        "--notify-codex",
        metavar="UUID|current",
        help="Opt in to one Codex CLI resume turn on completion. current uses CODEX_THREAD_ID.",
    )
    g.add_argument(
        "--on-complete",
        nargs=argparse.REMAINDER,
        help="Last option. Run executable [args...] event.json once, without a shell.",
    )


def main(argv=None):
    if (argv or sys.argv[1:])[:1] in (["_worker"], ["_supervise"]):
        p = argparse.ArgumentParser()
        p.add_argument("action")
        p.add_argument("directory")
        p.add_argument("--single", action="store_true")
        callbacks(p)
        args = p.parse_args(argv)
        return worker(args) if args.action == "_worker" else supervise(args)
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Install with python -m pip install -r requirements.txt
Desktop viewer: python LayerFEA.pyw [run1/result.json]
Example: python layerfea.py solve coupon.gcode --fix Z- --load Z+ --force 0 0 1 -o run1
Entire part: install requirements-gpu.txt and see python layerfea.py full -h.
View full-resolution fields: python fineviewer.py <job directory>.
For an assembled sparse solve install pypardiso with MKL, or crop with --bounds.
Input: a planar, single-material Bambu Studio .gcode.3mf or .gcode with feature comments.
Frame: bed X and Y, build direction Z. Re-slice after changing orientation or wall modifiers.
Resolution: each layer is preserved. Choose XY pitch below critical holes/gaps and check convergence.
Model: linear HEX8 with raster volume and path stiffness; elastic springs over adjoining bead footprints.
Index = sqrt((positive opening / tensile limit)^2 + (shear / shear limit)^2).
Default material values are examples. Calibrate them with your own printed coupons.
Direction sweep solves three unit loads and replays the governing direction. Snap mode assumes linear elasticity without friction or contact updates. Validate peaks at multiple pitches. Not a certification of strength.
Outputs: result.json, interfaces.csv, fields.npz. The supervisor emits one event.json per job.
For a detached job append --background --notify-codex current inside Codex or specify a session UUID.
This opts into one billable Codex CLI turn with numeric summaries. No polling and no automatic retries.
Alternatively append --background --on-complete python my_handler.py to receive the event path.
Check delivery.json for callback exit status. Keep the machine running until delivery.""",
    )
    sub = p.add_subparsers(dest="action", required=True)
    fine = sub.add_parser(
        "full",
        help="Full Bambu part, CUDA multigrid, per-road 3D heatmap",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="""One constant-layer Bambu part, starting at the bed. Install requirements-gpu.txt.
Use bed coordinates in mm. Each fix box holds all enclosed nodes. Each load selects
exposed Z- or Z+ faces by centroid. The values in cases are total [Fx,Fy,Fz] in N
for each patch in order. For the default all-direction search, use collinear forces.
An optional material object overrides Material defaults (MPa and N/mm^3).
Example JSON for coupon.gcode
{"fix":[{"box":[-1,-1,0,5,3,0]}],
 "loads":[{"box":[-1,-1,0.6,5,3,0.6],"side":"Z+"}],
 "cases":{"push":[[0,0,-1]]}}
python layerfea.py full coupon.gcode spec.json -o full-run
python fineviewer.py full-run
Result suffixes -1 specified load, -2 reverse, -3 worst direction.
Grid Z follows layer increments. Bridge bead heights are used for the display;
the mechanical model assigns each road footprint to its commanded layer.
Finite areas use sampled overlap. These linear elastic indices depend on mesh,
fixtures and calibration. Tiny edge contacts may inflate point maxima.""",
    )
    fine.add_argument("input")
    fine.add_argument("spec", help="Fixture and load JSON")
    fine.add_argument("-o", "--output", required=True)
    fine.add_argument("--plate", type=int, default=1)
    fine.add_argument("--object-id")
    fine.add_argument("--pitch", type=float, default=0.32, help="Maximum XY cell in mm")
    fine.add_argument("--sub", type=int, default=8, help="Footprint samples per edge")
    fine.add_argument("--no-sweep", action="store_true")
    fine.add_argument("--background", action="store_true")
    callbacks(fine)
    one = sub.add_parser(
        "solve",
        description="Bed axes in mm. Crop limits: xmin ymin zmin xmax ymax zmax. Without a box select the outermost plane. A load or probe box selects all exposed quads of the specified orientation within it. Use a fresh output folder.",
        epilog="Example: python layerfea.py solve coupon.gcode --fix Z- --load Z+ --force 0 0 1 -o run1 --background --notify-codex current",
    )
    batch = sub.add_parser(
        "batch",
        description="JSON array of cases with input, fix (array), load, force, optional material (object) and solve options. Relative paths use the JSON folder. One completion event.",
    )
    for cmd in (one, batch):
        cmd.add_argument("input")
        cmd.add_argument("-o", "--output")
        cmd.add_argument(
            "--background",
            action="store_true",
            help="Return a receipt immediately. A detached supervisor waits for the worker and handles success or failure.",
        )
        callbacks(cmd)
    one.add_argument("--plate", type=int, default=1)
    one.add_argument("--object-id")
    for key in ("bounds", "patch", "fixture-patch"):
        one.add_argument("--" + key, nargs=6, type=float, metavar="MM")
    sides = [k + s for k in "XYZ" for s in "-+"]
    one.add_argument("--fix", nargs="+", required=True, choices=sides)
    one.add_argument("--load", choices=sides, required=True)
    one.add_argument(
        "--opposite",
        type=float,
        nargs=6,
        metavar="MM",
        help="Apply an equal and opposite force to a second patch on the same side",
    )
    one.add_argument(
        "--root",
        type=float,
        nargs=6,
        metavar="MM",
        help="Optional snap root box for local peak stress and bond index",
    )
    one.add_argument(
        "--travel",
        type=float,
        metavar="MM",
        help="Snap opening travel along force direction. Scales force to hit average displacement at probe.",
    )
    one.add_argument(
        "--probe",
        type=float,
        nargs=6,
        metavar="MM",
        help="Hook surface box in bed coordinates. Defaults to press patch.",
    )
    one.add_argument(
        "--probe-side", choices=sides, help="Hook face direction. Defaults to load side."
    )
    one.add_argument(
        "--no-sweep",
        dest="sweep",
        action="store_false",
        help="Omit reverse, worst-direction scan and fields",
    )
    one.add_argument(
        "--force",
        type=float,
        nargs=3,
        required=True,
        metavar=("FX", "FY", "FZ"),
        help="Total force in N",
    )
    one.add_argument("--engine", choices=["scipy", "mkl", "auto"], default="auto")
    one.add_argument("--sub", type=int, default=10, help="Samples per cell edge")
    for k, d, helptext in [
        ("pitch", 1.0, "Maximum XY element width, mm"),
        ("neck", 1.0, "Nominal track overlap. Change only with material calibration"),
        ("modulus", 1800.0, "Isotropic matrix modulus, MPa"),
        ("poisson", 0.32, "Poisson ratio"),
        ("along", 650.0, "Additional axial road modulus, MPa"),
        ("kn", 15000.0, "Normal stiffness, N/mm^3"),
        ("kt", 5500.0, "Shear stiffness, N/mm^3"),
        ("tensile", 8.0, "Interface tensile limit, MPa"),
        ("shear", 5.0, "Interface shear limit, MPa"),
        ("bulk", 16.0, "Bulk von Mises reference, MPa"),
    ]:
        one.add_argument(
            "--" + k, type=float, default=d, help=f"{helptext} (default {d:g}, uncalibrated)"
        )
    return launch(p.parse_args(argv))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        if sys.stderr is not None:
            print(str(exc), file=sys.stderr)
        sys.exit(2)
