"""Verify release archives and run their installed CLI outside the checkout."""

import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email.parser import BytesHeaderParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
CASE = "examples/cases/imperial.json"
INPUTS = {CASE, "digitized/imperial/2002_pressure.csv", "digitized/imperial/2008_table1.csv"}
REQUIRED = INPUTS | {
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "uv.lock",
    "docs/cli.md",
    "tests/test_cli.py",
    "src/wellresponse/forward/radial.py",
    "src/wellresponse/cli.py",
    "results/synthetic_summary.csv",
}


def metadata(raw, version):
    headers = BytesHeaderParser().parsebytes(raw)
    if headers["Name"] != "wellresponse" or headers["Version"] != version:
        raise ValueError(f"Unexpected distribution {headers['Name']} {headers['Version']}")


def check_paths(names):
    for name in names:
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or "\\" in name
            or ":" in name
            or path.suffix.lower() in {".pdf", ".xlsx", ".zip"}
            or path.name.lower() == "shutdown_windows.csv"
            or "literature" in path.parts
            or any(part.startswith(".env") for part in path.parts)
        ):
            raise ValueError(f"Unexpected archive path {name!r}")


def inspect_archives(wheel, source, version):
    prefix = f"wellresponse-{version}"
    with zipfile.ZipFile(wheel) as archive:
        check_paths(archive.namelist())
        metadata(archive.read(f"{prefix}.dist-info/METADATA"), version)
        if archive.testzip() or "wellresponse/cli.py" not in archive.namelist():
            raise ValueError("Incomplete or corrupt wheel")
    with tarfile.open(source) as archive:
        files = {}
        for member in archive:
            root, _, name = member.name.partition("/")
            if root != prefix or not member.isfile() or not name or name in files:
                raise ValueError(f"Unexpected source archive entry {member.name!r}")
            files[name] = member
        check_paths(files)
        if missing := REQUIRED - files.keys():
            raise ValueError(f"Missing source files {sorted(missing)}")

        def read(name):
            return archive.extractfile(files[name]).read()

        metadata(read("PKG-INFO"), version)
        return {name: read(name) for name in INPUTS}


def smoke_test(package, version, inputs):
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, data in inputs.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        windows = os.name == "nt"
        scripts = root / "venv" / ("Scripts" if windows else "bin")
        python = scripts / ("python.exe" if windows else "python")
        wr = scripts / ("wr.exe" if windows else "wr")
        print(f"Testing {package.name}", flush=True)
        subprocess.run(
            ["uv", "venv", "--python", sys.executable, "venv"], cwd=root, env=env, check=True
        )
        subprocess.run(
            ["uv", "pip", "install", "--python", python, package], cwd=root, env=env, check=True
        )
        label = subprocess.check_output([wr, "--version"], cwd=root, env=env, text=True).strip()
        if label != f"WellResponse {version}":
            raise ValueError(f"Unexpected installed version {label!r}")
        subprocess.run([wr, "run", CASE, "-o", "run"], cwd=root, env=env, check=True)
        summary = json.loads((root / "run/summary.json").read_bytes())
        runs = {row["name"]: row for row in summary["runs"]}
        if (
            summary["versions"]["wellresponse"] != version
            or runs.keys() != {"curvature", "slope"}
            or any(row["status"] != "ok" for row in runs.values())
            or not math.isclose(runs["curvature"]["pressure_rms"], 1.01118, abs_tol=1e-4)
        ):
            raise ValueError(f"Unexpected Imperial replay {summary}")


def main(dist):
    # The project declares a static version. Keep this script stdlib-only on Python 3.10.
    manifest = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version\s*=\s*"([^"]+)"', manifest, re.MULTILINE)[1]
    wheel = dist / f"wellresponse-{version}-py3-none-any.whl"
    source = dist / f"wellresponse-{version}.tar.gz"
    if {*dist.glob("*.whl"), *dist.glob("*.tar.gz")} != {wheel, source}:
        raise ValueError(f"Expected only {wheel.name} and {source.name} in {dist}")
    inputs = inspect_archives(wheel, source, version)
    for package in (wheel, source):
        smoke_test(package, version, inputs)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
