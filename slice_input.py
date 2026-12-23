"""Inspect a local Bambu slice before choosing loads. Never send or execute G-code."""

import re
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from paths import gcode_bytes

SLICE_SUFFIXES = {".3mf", ".gcode"}
PLATE = re.compile(r"Metadata/plate_([1-9]\d*)\.gcode")
OBJECT = re.compile(
    rb"; (?:OBJECT_ID|start printing object[^\r\n:]*):[ \t]*(\d+)[ \t]*\r?$", re.M
)


@dataclass
class Slice:
    path: Path
    plates: list[int]
    plate: int
    objects: dict[str, str]
    layers: int
    info: str
    preview: bytes


def _small_entry(archive, name, limit=4_000_000):
    try:
        entry = archive.getinfo(name)
    except KeyError:
        return b""
    return archive.read(entry) if entry.file_size <= limit else b""


def _names(archive, plate):
    meta = _small_entry(archive, "Metadata/slice_info.config")
    if not meta or b"<!DOCTYPE" in meta:
        return {}
    try:
        plates = ET.fromstring(meta).findall("plate")
    except ET.ParseError:
        return {}
    for item in plates:
        index = item.find("metadata[@key='index']")
        if index is not None and index.get("value") == str(plate):
            return {
                row.get("identify_id"): row.get("name", "").strip()
                for row in item.findall("object")
                if row.get("skipped") != "true"
            }
    return {}


def inspect_slice(path, plate=None):
    path = Path(path).resolve()
    names, preview = {}, b""
    if path.suffix.lower() == ".3mf":
        with ZipFile(path) as archive:
            plates = sorted(
                {int(m[1]) for key in archive.namelist() if (m := PLATE.fullmatch(key))}
            )
            if not plates:
                raise ValueError(
                    "이 3MF에는 출력 경로가 없습니다. Bambu Studio에서 내보낸 .gcode.3mf를 여세요."
                )
            if plate is None:
                plate = plates[0]
            names = _names(archive, plate)
            preview = _small_entry(archive, f"Metadata/plate_{plate}.png")
    elif path.suffix.lower() == ".gcode":
        plates = [1]
        if plate is None:
            plate = 1
    else:
        raise ValueError("3MF 또는 G-code 파일을 선택하세요.")
    if plate not in plates:
        raise ValueError("선택한 플레이트에 출력 경로가 없습니다.")
    raw = gcode_bytes(path, plate)
    ids = sorted({i.decode("ascii") for i in OBJECT.findall(raw)}, key=int)
    objects = {i: names.get(i) or f"부품 {i}" for i in ids}
    header = raw[:256_000]
    labels = []
    for key in (b"printer_model", b"filament_type", b"layer_height"):
        match = re.search(rb"^; " + key + rb" = ([^\r\n]+)", header, re.M)
        if match:
            value = match[1].decode("utf-8", "replace").strip()[:64]
            labels.append(value + (" mm" if key == b"layer_height" else ""))
    layers = raw.count(b"; Z_HEIGHT:")
    labels.append(f"{layers:,}층")
    if len(objects) > 1:
        labels.append(f"부품 {len(objects)}개")
    return Slice(path, plates, plate, objects, layers, "   ·   ".join(labels), preview)
