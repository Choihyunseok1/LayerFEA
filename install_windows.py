"""Run with the LayerFEA environment's Python to install per-user Open With entries."""

import ctypes
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = "LayerFEA"
PROGID = "LayerFEA.Slice"
FORMATS = (".3mf", ".gcode")

# A separate GUI executable gives Explorer a stable application name and icon.
# No shell, Python file association, PATH lookup or terminal is involved.
LAUNCHER = r"""
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Windows.Forms;
[assembly: AssemblyTitle("LayerFEA")]
[assembly: AssemblyProduct("LayerFEA")]
class LayerFEA {
    [STAThread]
    static void Main(string[] args) {
        try {
            string script = SCRIPT_FILE;
            string options = "\"" + script + "\"";
            if (args.Length > 0) {
                string file = Path.GetFullPath(args[0]);
                string ext = Path.GetExtension(file).ToLowerInvariant();
                if (args.Length != 1 || (ext != ".3mf" && ext != ".gcode") || !File.Exists(file))
                    throw new ArgumentException("3MF 또는 G-code 파일 하나를 선택하세요.");
                options += " \"" + file + "\"";
            }
            Process.Start(new ProcessStartInfo(PYTHON_FILE, options) {
                UseShellExecute = false, CreateNoWindow = true,
                WorkingDirectory = Path.GetDirectoryName(script)
            });
        } catch (Exception e) {
            MessageBox.Show(e.Message, "LayerFEA", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }
}
"""


def build(target, pythonw, script):
    compiler = (
        Path(os.environ["SystemRoot"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    )
    if not pythonw.is_file() or not script.is_file():
        raise FileNotFoundError(
            "Run this installer in the LayerFEA Python environment."
        )
    code = LAUNCHER.replace("SCRIPT_FILE", json.dumps(str(script))).replace(
        "PYTHON_FILE", json.dumps(str(pythonw))
    )
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        source = Path(directory) / "LayerFEA.cs"
        source.write_text(code, encoding="utf-8-sig")
        binary = source.with_suffix(".exe")
        subprocess.run(
            [
                str(compiler),
                "/nologo",
                "/target:winexe",
                "/optimize+",
                "/r:System.Windows.Forms.dll",
                "/win32icon:" + str(ROOT / "LayerFEA.ico"),
                "/out:" + str(binary),
                str(source),
            ],
            check=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        os.replace(binary, target)


def register(target):
    import winreg as reg

    def put(path, key, value):
        with reg.CreateKeyEx(
            reg.HKEY_CURRENT_USER, "Software\\" + path, 0, reg.KEY_SET_VALUE
        ) as h:
            reg.SetValueEx(
                h, key, 0, reg.REG_NONE if value is None else reg.REG_SZ, value
            )

    app = "Classes\\Applications\\" + target.name
    file_type = "Classes\\" + PROGID
    caps = NAME + "\\Capabilities"
    icon = f'"{target}",0'
    for key in (app, file_type):
        put(key + "\\DefaultIcon", "", icon)
        put(key + "\\shell\\open\\command", "", f'"{target}" "%1"')
    put(app, "FriendlyAppName", NAME)
    put(file_type, "", "LayerFEA 3D print")
    put(file_type + "\\Application", "ApplicationName", NAME)
    put(file_type + "\\Application", "ApplicationIcon", icon)
    put(file_type + "\\Application", "AppUserModelID", "LayerFEA.Desktop")
    put(caps, "ApplicationName", NAME)
    put(caps, "ApplicationDescription", "3D 프린팅 슬라이스 구조 해석")
    put(caps, "ApplicationIcon", icon)
    for ext in FORMATS:
        put(app + "\\SupportedTypes", ext, "")
        put("Classes\\" + ext + "\\OpenWithProgids", PROGID, None)
        put(caps + "\\FileAssociations", ext, PROGID)
    put("RegisteredApplications", NAME, "Software\\" + caps)
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)


if __name__ == "__main__":
    if sys.platform != "win32" or sys.prefix == sys.base_prefix:
        sys.exit("Use the LayerFEA virtual environment on Windows.")
    target = Path(os.environ["LOCALAPPDATA"]) / "Programs/LayerFEA/LayerFEA.exe"
    build(target, Path(sys.executable).with_name("pythonw.exe"), ROOT / "LayerFEA.pyw")
    register(target)
    print(target)
