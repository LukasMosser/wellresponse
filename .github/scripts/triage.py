"""Map issue forms and lifecycle events to a small set of repository labels."""

import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

AREAS = {
    "Inverse solver": "inverse",
    "Forward models": "forward",
    "Multiwell": "multiwell",
    "CLI and file formats": "cli",
    "Validation and benchmarks": "validation",
    "Documentation and examples": "documentation",
    "CI and release": "ci",
}
STAGES = {"triage", "needs info", "ready", "in progress"}


def changes(event, issue):
    """Return labels to add and remove, preserving unrelated maintainer choices."""
    labels = {label["name"] for label in issue["labels"]}
    stages = labels & STAGES
    if issue["state"] == "closed":
        return set(), stages

    action = event["action"]
    add = set()
    stage = None
    if action in {"opened", "reopened"}:
        # GitHub renders the dropdown as the first section. Ignore free-form text.
        match = re.match(r"\s*### Area\s*\n\s*([^\r\n]+)", issue.get("body") or "")
        if match and not labels.intersection(AREAS.values()):
            area = AREAS.get(match[1].strip())
            if area:
                add.add(area)
        if not stages:
            stage = "in progress" if issue["assignees"] else "triage"
    elif action == "labeled":
        selected = event["label"]["name"]
        if selected in stages:
            stage = selected
            # A later label may already be visible while this event was queued.
            stages &= {label["name"] for label in event["issue"]["labels"]}
    elif action == "assigned" and issue["assignees"]:
        stage = "in progress"
    elif action == "unassigned" and not issue["assignees"] and "in progress" in stages:
        stage = "ready"
    if stage:
        add.add(stage)
    return add - labels, stages - {stage} if stage else set()


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    number = int(event["issue"]["number"])
    path = f"repos/{os.environ['GITHUB_REPOSITORY']}/issues/{number}"
    # Read current state when queued events arrive late. Never pass issue text to a shell.
    issue = json.loads(subprocess.check_output(["gh", "api", path]))
    add, remove = changes(event, issue)
    if add:
        subprocess.run(
            ["gh", "api", "--silent", "--method", "POST", path + "/labels", "--input", "-"],
            input=json.dumps({"labels": sorted(add)}),
            text=True,
            check=True,
        )
    for label in sorted(remove):
        endpoint = f"{path}/labels/{quote(label, safe='')}"
        subprocess.run(["gh", "api", "--silent", "--method", "DELETE", endpoint], check=True)


if __name__ == "__main__":
    main()
