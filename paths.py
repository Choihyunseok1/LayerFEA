"""Read print-relative, positive deposition moves from Bambu Studio text G-code."""

import collections
import hashlib
import math
import re
import zipfile
from pathlib import Path

import numpy as np

ROLES = {
    "Outer wall": "wall",
    "Inner wall": "wall",
    "Overhang wall": "wall",
    "Sparse infill": "infill",
    "Internal solid infill": "solid",
    "Gap infill": "solid",
    "Bottom surface": "skin",
    "Top surface": "skin",
    "Floating vertical shell": "wall",
    "Bridge": "bridge",
    "Internal Bridge": "bridge",
    "Internal bridge": "bridge",
    "Ironing": "skin",
    "Solid infill": "solid",
    "Thin wall": "wall",
}
SKIP = ("Support", "Brim", "Skirt", "Custom", "Prime tower", "Wipe tower", "Flush", "Raft", "Seam")
WORD = re.compile(rb"([XYZIJREF])\s*(-?(?:\d+(?:\.\d*)?|\.\d+))")


def gcode_bytes(path, plate=1):
    path = Path(path)
    if path.name.lower().endswith(".3mf"):
        with zipfile.ZipFile(path) as z:
            key = "Metadata/plate_%d.gcode" % plate
            if key not in z.namelist():
                raise ValueError(
                    "슬라이스를 내보낸 .gcode.3mf와 판 번호를 확인하세요. 편집용 3MF에는 경로가 없습니다."
                )
            data = z.read(key)
            if key + ".md5" in z.namelist():
                if (
                    z.read(key + ".md5").strip().lower()
                    != hashlib.md5(data, usedforsecurity=False).hexdigest().encode()
                ):
                    raise ValueError("3MF 내부 G-code 체크섬 불일치")
    else:
        data = path.read_bytes()
    if b"; Z_HEIGHT:" not in data or b"; FEATURE:" not in data:
        raise ValueError("Bambu Studio 텍스트 G-code의 Z_HEIGHT, FEATURE 정보가 필요합니다.")
    return data


def arc(a, b, x, y, par, clockwise, tol):
    if b"I" not in par and b"J" not in par:
        raise ValueError("압출 원호에 중심 I/J가 없습니다.")
    cx, cy = a + par.get(b"I", 0), b + par.get(b"J", 0)
    rad = math.hypot(a - cx, b - cy)
    if rad < 1e-7 or abs(math.hypot(x - cx, y - cy) - rad) > max(0.05, rad * 0.005):
        raise ValueError("G2/G3 원호 반지름 불일치")
    start = math.atan2(b - cy, a - cx)
    sign = -1 if clockwise else 1
    span = ((math.atan2(y - cy, x - cx) - start) * sign) % (2 * math.pi)
    if span < 1e-8:
        span = 2 * math.pi
    step = min(math.pi / 12, 2 * math.acos(max(-1, 1 - min(tol, rad) / rad)))
    count = max(1, math.ceil(span / step))
    if count > 50000:
        raise ValueError("원호 구간 수 초과")
    for i in range(1, count):
        ang = start + sign * span * i / count
        yield (cx + rad * math.cos(ang), cy + rad * math.sin(ang))
    yield x, y


def read(path, plate=1, object_id=None, bounds=None):
    raw = gcode_bytes(path, plate)
    meta = {"sha256": hashlib.sha256(raw).hexdigest(), "plate": int(plate)}
    for k in [
        "printer_model",
        "filament_type",
        "nozzle_diameter",
        "wall_loops",
        "layer_height",
        "sparse_infill_density",
    ]:
        match = re.search(rb"^; " + k.encode() + rb" = ([^\r\n]+)", raw, re.M)
        if match:
            meta[k] = match[1].decode("utf-8", "replace")[:100]
    if bounds is None:
        bounds = [-1e6] * 3 + [1e6] * 3
    x0, y0, z0, x1, y1, z1 = map(float, bounds)
    xy_abs = True
    e_abs = True
    x = y = e = 0.0
    z = None
    w = None
    h = None
    rid = None
    kind = ""
    layer = 0
    ids = set()
    layers = []
    bucket = []
    skipped = collections.Counter()
    roles = collections.Counter()
    narc = 0
    zl = None
    for rawline in raw.splitlines():
        line = rawline.strip()
        if not line:
            continue
        if line.startswith(b";"):
            if line.startswith(b"; Z_HEIGHT:"):
                if bucket:
                    layers.append((layer, z, zl, np.array(bucket, float)))
                    bucket = []
                q = round(float(line.partition(b":")[2]), 5)
                if z is not None and q <= z:
                    raise ValueError("순차 출력은 부품별로 한 판씩 내보내세요.")
                zl = q - (z or 0.0)
                z = q
                layer += 1
                kind = ""
                h = None
            elif line.startswith(b"; LAYER_HEIGHT:"):
                h = float(line.partition(b":")[2])
            elif line.startswith(b"; LINE_WIDTH:"):
                w = float(line.partition(b":")[2])
            elif line.startswith(b"; OBJECT_ID:"):
                rid = line.partition(b":")[2].strip().decode("ascii")
            elif line.startswith(b"; start printing object"):
                rid = line.rsplit(b":", 1)[-1].strip().decode("ascii")
            elif line.startswith(b"; FEATURE:"):
                kind = line.partition(b":")[2].strip().decode("utf8", "replace")
            continue
        code = line.partition(b";")[0].strip()
        cmd = code.split(None, 1)[0]
        if cmd in (b"M82", b"M83"):
            e_abs = cmd == b"M82"
            continue
        if cmd in (b"G90", b"G91"):
            xy_abs = cmd == b"G90"
            continue
        if cmd == b"G20":
            raise ValueError("mm 단위 파일만 지원합니다.")
        if cmd not in (b"G0", b"G1", b"G2", b"G3", b"G92"):
            continue
        p = {k: float(v) for k, v in WORD.findall(code)}
        if cmd == b"G92":
            x, y, e = p.get(b"X", x), p.get(b"Y", y), p.get(b"E", e)
            continue
        a, b = x, y
        x, y = (
            (p.get(b"X", x), p.get(b"Y", y))
            if xy_abs
            else (x + p.get(b"X", 0.0), y + p.get(b"Y", 0.0))
        )
        if b"E" not in p:
            continue
        de = p[b"E"] - e if e_abs else p[b"E"]
        e += de
        is_arc = cmd in (b"G2", b"G3")
        if z is None or de <= 0 or not kind or (x == a and y == b and not is_arc):
            continue
        if kind.startswith(SKIP):
            skipped[kind] += 1
            continue
        if kind not in ROLES:
            raise ValueError("미지원 압출 유형 " + kind)
        if rid is not None:
            ids.add(rid)
        if object_id is not None and str(object_id) != rid:
            continue
        if z <= z0 + 1e-6 or z - zl >= z1 - 1e-6:
            continue
        if not w or not 0 < w < 20 or not h or not 0 < h < 5:
            raise ValueError("압출 선폭 또는 층 높이가 잘못되었습니다.")
        # A support-only plane may lie between two model layers. Preserve the bead height.
        hh = round(h, 4)
        if is_arc:
            narc += 1
        for u, v in arc(a, b, x, y, p, cmd == b"G2", 0.012) if is_arc else [(x, y)]:
            if (
                max(a, u) + w / 2 >= x0
                and min(a, u) - w / 2 <= x1
                and max(b, v) + w / 2 >= y0
                and min(b, v) - w / 2 <= y1
                and abs(a - u) + abs(b - v) > 1e-8
            ):
                bucket.append((a, b, u, v, w, hh))
                roles[ROLES[kind]] += 1
            a, b = u, v
    if bucket:
        layers.append((layer, z, zl, np.array(bucket, float)))
    if not layers:
        raise ValueError("선택한 영역에 출력 경로가 없습니다.")
    if len(ids) > 1 and object_id is None:
        raise ValueError("한 부품을 선택하세요. OBJECT_ID = " + ", ".join(sorted(ids)))
    meta.update(
        layers=layer,
        object_ids=sorted(ids),
        object_id=str(object_id) if object_id is not None else next(iter(ids), None),
        roles=dict(roles),
        excluded=dict(skipped),
        arcs=narc,
    )
    return layers, meta


def raster(seg, x0, y0, nx, ny, sx, sy, sub, neck):
    """Rasterize swept capsules at pixel centers. Keep one direction per occupied sample."""
    a, b, c, d, w, _ = seg.T
    dx = c - a
    dy = d - b
    flip = np.abs(dy / sy) > np.abs(dx / sx)
    out = np.zeros(nx * ny, dtype=np.uint8)
    bonded = np.zeros(nx * ny, dtype=bool)
    ang = np.rint(np.arctan2(dy, dx) * 8 / np.pi).astype(int) % 8 + 1
    for vert in (False, True):
        choose = np.nonzero(flip == vert)[0]
        if not len(choose):
            continue
        u, v, du, dv, U, V, du0, dv0, nu, nv = (
            (b, a, dy, dx, y0, x0, sy, sx, ny, nx)
            if vert
            else (a, b, dx, dy, x0, y0, sx, sy, nx, ny)
        )
        left = np.maximum(0, np.floor((np.minimum(u, u + du) - U - w / 2) / du0)).astype(int)
        r = np.minimum(nu, np.ceil((np.maximum(u, u + du) - U + w / 2) / du0)).astype(int)
        count = np.maximum(r[choose] - left[choose], 0)
        ids = np.repeat(choose, count)
        if not ids.size:
            continue
        i = left[ids] + np.arange(len(ids)) - np.repeat(count.cumsum() - count, count)
        q = U + (i + 0.5) * du0 - u[ids]
        near = v[ids] + np.clip(q / du[ids], 0, 1) * dv[ids]
        j0 = np.floor((near - V) / dv0).astype(int)
        half = int(np.ceil(w[choose].max() / dv0)) + 1
        # Limit temporary arrays even for long diagonal infill.
        for step in range(0, len(ids), 30000):
            sl = slice(step, step + 30000)
            j = j0[sl, None] + np.arange(-half, half + 1)
            idx = ids[sl, None]
            x = q[sl, None]
            y = V + (j + 0.5) * dv0 - v[idx]
            t = np.clip((x * du[idx] + y * dv[idx]) / (du[idx] ** 2 + dv[idx] ** 2), 0, 1)
            dist = (x - du[idx] * t) ** 2 + (y - dv[idx] * t) ** 2
            pix = np.where((j >= 0) & (j < nv) & (dist <= (0.5 * w[idx]) ** 2))
            jj = j[pix]
            ii = i[sl][pix[0]]
            s = ids[sl][pix[0]]
            address = ii * nx + jj if vert else jj * nx + ii
            out[address] = ang[s]
            bonded[address[dist[pix] <= (0.5 * neck * w[s]) ** 2]] = True

    def tiles(x):
        return (
            x.reshape(ny // sub, sub, nx // sub, sub).transpose(0, 2, 1, 3).reshape(-1, sub * sub)
        )

    return tiles(out), tiles(bonded)
