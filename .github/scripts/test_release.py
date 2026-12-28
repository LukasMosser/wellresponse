"""Release configuration must reject mismatched versions and stale CI evidence."""

import unittest
from unittest.mock import patch

import release


class ReleaseTests(unittest.TestCase):
    def test_exact_tag(self):
        self.assertEqual(release.check_tag("0.9.0", "v0.9.0"), "v0.9.0")
        for tag in ["0.9.0", "v0.9.1", "v0.9.0\n", "v0.9.0-rc.1", ""]:
            with self.assertRaises(ValueError):
                release.check_tag("0.9.0", tag)
        with self.assertRaises(ValueError):
            release.check_tag("dev", "vdev")

    def test_release_requires_verified_tip(self):
        def check(tip, runs):
            replies = [{"commit": {"sha": tip}}, {"workflow_runs": runs}]
            with patch.object(release, "api", side_effect=replies):
                release.verified("current")

        good = [{"head_sha": "current", "conclusion": "success"}]
        check("current", good)
        with self.assertRaises(ValueError):
            check("newer", good)
        for runs in (
            [],
            [{"head_sha": "older", "conclusion": "success"}],
            [{"head_sha": "current", "conclusion": None}],
            [{"head_sha": "current", "conclusion": "failure"}],
        ):
            with self.assertRaises(ValueError):
                check("current", runs)
