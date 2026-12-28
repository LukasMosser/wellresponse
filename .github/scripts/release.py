"""Validate the requested tag and the exact main commit before building."""

import json
import os
import re
import subprocess
from pathlib import Path

import tomllib

REPO = "LukasMosser/wellresponse"


def check_tag(version, requested):
    # Stable versions only. Do not interpret arbitrary dispatch input as a Git ref.
    if not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}", version, re.ASCII):
        raise ValueError("Use a stable X.Y.Z version in pyproject.toml")
    if requested != f"v{version}":
        raise ValueError(f"The release tag must be v{version}")
    return requested


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", f"repos/{REPO}/{path}"]))


def verified(sha):
    if api("branches/main")["commit"]["sha"] != sha:
        raise ValueError("main has advanced. Start a new run on the latest commit.")
    runs = api(f"actions/workflows/ci.yml/runs?branch=main&event=push&head_sha={sha}&per_page=1")
    latest = runs["workflow_runs"]
    if not latest or latest[0]["head_sha"] != sha or latest[0]["conclusion"] != "success":
        raise ValueError("Wait for a successful main CI run on this exact revision.")


if __name__ == "__main__":
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    tag = check_tag(project["version"], os.environ["RELEASE_TAG"])
    verified(os.environ["GITHUB_SHA"])
    print(f"Verified {tag} at {os.environ['GITHUB_SHA']}")
