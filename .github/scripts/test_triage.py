"""Offline checks for issue routing and the labels shared with GitHub forms."""

import json
import unittest
from pathlib import Path

import triage

GITHUB = Path(__file__).resolve().parents[1]


def route(action, *labels, body=None, selected="", assigned=False, closed=False):
    issue = {
        "state": "closed" if closed else "open",
        "body": body,
        "labels": [{"name": name} for name in labels],
        "assignees": [{}] if assigned else [],
    }
    return triage.changes({"action": action, "label": {"name": selected}, "issue": issue}, issue)


class TriageTests(unittest.TestCase):
    def test_manifest_and_forms(self):
        labels = json.loads((GITHUB / "labels.json").read_text())
        self.assertTrue((triage.STAGES | set(triage.AREAS.values())) <= labels.keys())
        forms = sorted((GITHUB / "ISSUE_TEMPLATE").glob("[0-9]*.yml"))
        self.assertEqual(len(forms), 4)
        for path in forms:
            text = path.read_text()
            for option in triage.AREAS:
                self.assertIn(f"- {option}\n", text)
            line = next(s for s in text.splitlines() if s.startswith("labels: "))
            self.assertTrue(set(json.loads(line.removeprefix("labels: "))) <= labels.keys())

    def test_intake_is_idempotent(self):
        body = "### Area\r\n\r\nMultiwell\r\n\r\n### Objective\r\nFix this"
        self.assertEqual(route("opened", "bug", body=body), ({"triage", "multiwell"}, set()))
        self.assertEqual(route("reopened", "ready", "inverse", body=body), (set(), set()))

    def test_untrusted_issue_text_cannot_change_status(self):
        for body in (None, "### Area\n\nready", "### Area\n\nOther\n\n### Area\n\nCLI"):
            self.assertEqual(route("opened", body=body), ({"triage"}, set()))

    def test_manual_stage_preserves_topic_labels(self):
        self.assertEqual(
            route("labeled", "ready", "needs info", "task", "cli", selected="ready"),
            (set(), {"needs info"}),
        )
        self.assertEqual(route("labeled", "triage", selected="ready"), (set(), set()))
        self.assertEqual(route("labeled", "triage", "bug", selected="bug"), (set(), set()))

    def test_old_event_does_not_strip_a_newer_stage(self):
        ready = {"name": "ready"}
        later = {"name": "needs info"}
        event = {"action": "labeled", "label": ready, "issue": {"labels": [ready]}}
        now = {"state": "open", "labels": [ready, later]}
        self.assertEqual(triage.changes(event, now), (set(), set()))

    def test_assignment_and_closure(self):
        self.assertEqual(route("assigned", "ready", assigned=True), ({"in progress"}, {"ready"}))
        self.assertEqual(route("unassigned", "in progress", assigned=True), (set(), set()))
        self.assertEqual(route("unassigned", "in progress"), ({"ready"}, {"in progress"}))
        self.assertEqual(route("unassigned", "needs info"), (set(), set()))
        self.assertEqual(route("closed", "bug", "ready", closed=True), (set(), {"ready"}))


if __name__ == "__main__":
    unittest.main()
