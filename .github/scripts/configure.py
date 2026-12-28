"""Preview repository labels and protections. Use --apply to reconcile these settings."""

import argparse
import json
import subprocess
from pathlib import Path

REPO = "LukasMosser/wellresponse"
ROOT = Path(__file__).resolve().parents[1]


def api(path, method="GET", data=None):
    command = ["gh", "api", "--method", method, f"repos/{REPO}{path}"]
    if data is not None:
        command.extend(["--input", "-"])
    output = subprocess.check_output(
        command, text=True, input=json.dumps(data) if data is not None else None
    )
    return json.loads(output) if output else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="make the requested changes")
    parser.add_argument(
        "--rules", action="store_true", help="also install the branch and tag rules"
    )
    args = parser.parse_args()
    repo = api("")
    if repo["full_name"] != REPO or repo["private"] or not repo["permissions"]["admin"]:
        raise SystemExit("Expected admin access to the public WellResponse repository")

    def change(method, path, payload):
        print(method, path, payload.get("name", ""), flush=True)
        if args.apply:
            api(path, method, payload)

    current = {item["name"]: item for item in api("/labels?per_page=100")}
    for name, (color, description) in json.loads((ROOT / "labels.json").read_text()).items():
        fields = {"color": color, "description": description}
        if name not in current:
            change("POST", "/labels", {"name": name, **fields})
        elif any(current[name].get(key) != value for key, value in fields.items()):
            from urllib.parse import quote

            change("PATCH", f"/labels/{quote(name, safe='')}", fields)

    if not args.rules:
        return
    if repo["default_branch"] != "main":
        raise SystemExit("Review CI and release triggers before changing the default branch")
    rules = {r["name"]: r for r in api("/rulesets?per_page=100")}
    for path in sorted((ROOT / "rulesets").glob("*.json")):
        rule = json.loads(path.read_text())
        old = rules.get(rule["name"])
        if old is None:
            change("POST", "/rulesets", rule)
        elif old["source"].lower() == REPO.lower():
            change("PUT", f"/rulesets/{old['id']}", rule)
        else:
            raise SystemExit("Cannot edit inherited rulesets")


if __name__ == "__main__":
    main()
