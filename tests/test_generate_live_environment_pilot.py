"""Check the review split, reusable scenario inputs, and reproducible output."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/textworld"))
import generate_live_environment_pilot as pilot


class EnvironmentPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = json.loads((ROOT / "resources/models/games/live_navigation.json").read_text(encoding="utf-8-sig"))
        cls.starter_manifest, cls.starters = pilot.read_starters(pilot.STARTERS)

    def generate(self, **options):
        return pilot.generate(self.snapshot, self.starter_manifest, self.starters, **options)

    def test_initial_batch_preserves_starters_and_excludes_evaluation_from_courses(self):
        goals, manifest, profiles = self.generate()
        rows = manifest["assignments"]
        self.assertEqual(len(goals), 32)
        self.assertEqual(len({goal["id"] for goal in goals}), 32)
        self.assertEqual(len({goal["prompt"] for goal in goals}), 32)
        self.assertEqual(Counter((row["course_id"], row["split"]) for row in rows), {
            (starter["course_id"], split): count for starter in self.starter_manifest["assignments"]
            for split, count in (("practice", 3), ("evaluation", 1))})
        by_id = {goal["id"]: goal for goal in goals}
        for starter in self.starters:
            self.assertEqual(by_id[starter["id"]], starter)
        evaluation_ids = {row["source_id"] for row in rows if row["split"] == "evaluation"}
        practice_ids = {goal_id for members in manifest["practice_course_membership"].values() for goal_id in members}
        self.assertEqual(len(practice_ids), 24)
        self.assertFalse(practice_ids & evaluation_ids)
        self.assertEqual(len(profiles), 3)
        self.assertFalse(any(set(goal) & {"answer", "execute", "review_checks", "profile"} for goal in goals))

    def test_practice_growth_preserves_held_out_goals_and_profiles(self):
        prior, expanded = self.generate(), self.generate(per_course=7)
        def evaluation(batch):
            goals, manifest, profiles = batch
            return [(goal, row, profiles[row["profile"]])
                    for goal, row in zip(goals, manifest["assignments"], strict=True) if row["split"] == "evaluation"]
        self.assertEqual(evaluation(prior), evaluation(expanded))
        self.assertEqual(expanded[1]["practice_count"], 48)

    def test_generated_application_goals_use_their_own_profile(self):
        _, manifest, profiles = self.generate()
        for row in manifest["assignments"]:
            if "profile" not in row:
                continue
            with self.subTest(goal=row["source_id"]):
                profile_name = row["profile"]
                self.assertTrue(profile_name.startswith(f"profiles/{row['split']}-"))
                apps = profiles[profile_name]
                checks = row["review_checks"]
                if "catalog_total" in checks:
                    self.assertEqual(checks["catalog_total"], len(apps))
                if "application" in checks:
                    self.assertIn(checks["application"], {app["name"] for app in apps if app["available"]})
                call = checks.get("rejected_call")
                if call and "offset" in call["arguments"]:
                    args = call["arguments"]
                    self.assertTrue(args["offset"] > len(apps) or not 1 <= args["limit"] <= 50)

    def test_output_is_reproducible_and_keeps_existing_review_data(self):
        files = pilot.batch_files(*self.generate())
        self.assertEqual(files, pilot.batch_files(*self.generate()))
        self.assertEqual(len(files["practice_goals.jsonl"].splitlines()), 24)
        self.assertEqual(len(files["evaluation_goals.jsonl"].splitlines()), 8)
        with TemporaryDirectory() as directory:
            output = Path(directory) / "pilot"
            pilot.save_batch(output, files)
            pilot.save_batch(output, files)
            updated_review = output / "manifest.json"
            updated_review.write_text("review in progress", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different data"):
                pilot.save_batch(output, files)
            self.assertEqual(updated_review.read_text(encoding="utf-8"), "review in progress")

    def test_transfer_practice_editor_cases_have_distinct_saved_text_checks(self):
        goals, manifest, profiles = self.generate()
        files = pilot.batch_files(goals, manifest, profiles)
        cases = [(goal, assignment) for goal, assignment in zip(goals, manifest["assignments"], strict=True)
                 if "expected_text" in assignment.get("review_checks", {})]
        self.assertEqual([row["course_name"] for _, row in cases], ["Transfer and Combine"] * 2)
        self.assertEqual([row["split"] for _, row in cases], ["practice", "practice"])
        for goal, row in cases:
            checks = row["review_checks"]
            document = checks["document"]
            initial = files[f"{row['profile']}/drives/{document}"]
            if "match" in checks:
                self.assertEqual(initial.count(checks["match"]), 1)
                expected = initial.replace(checks["match"], checks["replacement"], 1)
            else:
                lines = initial.splitlines(keepends=True)
                self.assertEqual(lines[1], checks["obsolete_line"] + "\n")
                lines[1] = checks["inserted_line"] + "\n"
                expected = "".join(lines)
            self.assertNotIn("editor_tool_order", checks)
            self.assertNotEqual(initial, expected)
            self.assertEqual(checks["expected_text"], expected)
            self.assertIn(document, goal["prompt"])
            self.assertNotIn(checks["expected_text"], goal["prompt"])

    def test_visible_goals_leave_tool_discovery_and_call_syntax_open(self):
        tool_ids = []
        for path in (ROOT / "plugins").glob("*/*.tools.json"):
            manifest = json.loads(path.read_text(encoding="utf-8-sig"))
            if namespace := manifest.get("tool_namespace"):
                tool_ids.extend(f"{namespace}.{tool['tool_id']}" for tool in manifest["tools"])
        self.assertIn("editor.search", tool_ids)
        pattern = r"(?<![\w.])(?:" + "|".join(map(re.escape, tool_ids)) + r")(?![\w.])"
        goals, manifest, _ = self.generate()
        for goal, assignment in zip(goals, manifest["assignments"], strict=True):
            with self.subTest(goal=goal["id"]):
                visible = json.dumps({key: goal[key] for key in ("name", "prompt", "goal")})
                self.assertNotRegex(visible, pattern)
                self.assertNotRegex(visible, r"(?i)\buse inventory\b|\breturned range\b|\boffset\s+\d+\b|\blimit\s+\d+\b")
                if assignment["course_name"] == "Single Step Action":
                    self.assertIn("Capability discovery and contract inspection are allowed", visible)
                    self.assertNotIn("one world command", visible)


if __name__ == "__main__":
    unittest.main()
