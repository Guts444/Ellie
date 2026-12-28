"""Fast scoring tests. No Hermes, models, provider credentials or network."""

import copy
import json
import unittest
from pathlib import Path

from evaluation.corpus import SEEDS, SIZES, TOPICS, history, questions
from evaluation.lifecycle import PROFILES, REPLAY, inspect_facts
from evaluation.report import lifecycle_report
from evaluation.scoring import paired, score, validate

RESULTS = Path(__file__).parent / "results/v1"


class EvaluationTests(unittest.TestCase):
    def test_fixture_design(self):
        self.assertEqual(len(TOPICS), 24)
        for seed in SEEDS:
            short, long = (history(seed, n) for n in SIZES)
            self.assertEqual(long[: len(short)], short)
            self.assertEqual(len(set(questions(seed))), 48)
            self.assertEqual(len(dict(long)), 384)
            self.assertEqual(len(set(dict(long).values())), 384)
            ids = list(dict(short))
            for t in TOPICS:
                self.assertLess(
                    ids.index(t["id"] + ".original"), ids.index(t["id"] + ".revision")
                )

    def test_hit_does_not_hide_stale_first(self):
        row = {
            "topic": "clay",
            "kind": "current",
            "hits": ["clay.original", "loom.other", "clay.revision"],
        }
        self.assertEqual(
            score(row),
            {"found": True, "first": False, "reciprocal": 1 / 3, "stale_first": True},
        )
        self.assertTrue(score({**row, "kind": "change"})["both"])
        row["hits"].pop()
        self.assertTrue(score(row)["stale_first"])
        self.assertFalse(score({**row, "kind": "change"})["both"])
        self.assertFalse(any(score({**row, "hits": []}).values()))

    def test_do_not_credit_negation_loss_or_wrong_source(self):
        pos, decoy = PROFILES["station"][0][2:4]

        def fact(text, source):
            return {
                "fact": {"text": text},
                "evidence": [{"quote": text, "messageId": source}],
            }

        rows = [
            fact("licorice", 1),
            fact(pos.text, 2),
            fact(decoy.text, 3),
            fact(pos.text, 1),
            fact(pos.text, 1),
        ]
        accepted, extra = inspect_facts(rows, {1: pos, 3: decoy})
        self.assertEqual(list(accepted), [pos])
        self.assertEqual(len(extra), 4)

    def test_labeled_distractors_and_controls(self):
        self.assertEqual(len(PROFILES), 3)
        for sessions in PROFILES.values():
            self.assertEqual(len(sessions), 2)
            for index, batch in enumerate(sessions):
                self.assertEqual(len(batch), 7)
                self.assertEqual([t.label for t in batch[:3]], ["A", "B", "CD"[index]])
                self.assertEqual(batch[-1].label, "opt_out")
                for t in batch:
                    self.assertIn(t.marker, t.text + t.reply)

    def test_reject_missing_cases_and_unknown_hits(self):
        rows = json.loads((RESULTS / "retrieval.json").read_text())
        validate(rows)
        with self.assertRaises(ValueError):
            validate(rows[:-1])
        malformed = copy.deepcopy(rows)
        malformed[0]["rows"][0]["hits"] = ["nonexistent"]
        with self.assertRaises(ValueError):
            validate(malformed)
        rows[0]["rows"].pop()
        with self.assertRaises(ValueError):
            validate(rows)

    def test_paired_identical_runs_have_zero_gap(self):
        rows = [
            {"topic": t["id"], "kind": "current", "hits": [t["id"] + ".revision"]}
            for t in TOPICS
        ]
        self.assertEqual(paired({"semantic": rows, "other": rows}, "other"), (0, 0, 0))

    def test_detect_wrong_recording(self):
        record = json.loads((RESULTS / "lifecycle.json").read_text())
        tape = json.loads(REPLAY.read_text(encoding="utf8"))
        lifecycle_report(record, tape)
        tape.pop("garden-0")
        with self.assertRaises(ValueError):
            lifecycle_report(record, tape)


if __name__ == "__main__":
    unittest.main()
