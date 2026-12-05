"""Offline blinding/schema checks; no production arrays, learner or API calls."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.semanticurban import discovery_judgment as j


def entries():
    return [dict(trial_id=trial, public=dict(delta_code="def f(): return 1", new_outputs=[]),
                 private=dict(candidate_id="private-" + trial, source_path="E:/private/" + trial)) for trial in j.TRIALS]


def result():
    ids = ["B" + str(i) for i in range(1, 7)]
    return dict(ranking=[[identity] for identity in ids], abstain=False, selected_for_testing=ids[:2],
        judgments=[dict(id=identity, reasoning="Plausible contribution", recipient_dependence="Conditional on collection",
                        uncertainty="Learner utility unknown") for identity in ids],
        overall_reasoning="Substantive input-only comparison", limitations=["No learner outcomes"])


class BlindedJudgmentTests(unittest.TestCase):
    def test_blinding_removes_provenance_and_randomizes_orders_reproducibly(self):
        payloads, private = j.blind_bank(dict(code={"delta.py": "pass"}), entries())
        again, index = j.blind_bank(dict(code={"delta.py": "pass"}), list(reversed(entries())))
        self.assertEqual(payloads, again)
        self.assertEqual(private, index)
        text = str(payloads)
        self.assertNotIn("private-", text)
        self.assertNotIn("source_path", text)
        self.assertNotIn("o1", text)
        self.assertEqual(len({tuple(x["id"] for x in payload["alternatives"]) for payload in payloads}), 3)

    def test_ties_and_full_abstention_are_valid(self):
        value = result()
        ids = ["B" + str(i) for i in range(1, 7)]
        j.validate_judgment(value, ids)
        value.update(ranking=[ids], abstain=True, selected_for_testing=[])
        j.validate_judgment(value, ids)

    def test_incomplete_or_duplicate_rankings_and_excess_selection_are_rejected(self):
        ids = ["B" + str(i) for i in range(1, 7)]
        for changes in (dict(ranking=[["B1"]]), dict(ranking=[["B1"] * 6]),
                        dict(selected_for_testing=["B1", "B2", "B3"]),
                        dict(selected_for_testing=["B2"]), dict(abstain=True)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                j.validate_judgment({**result(), **changes}, ids)

    def test_one_reasoned_judgment_per_item_is_required(self):
        value = result()
        value["judgments"][0]["uncertainty"] = ""
        with self.assertRaises(ValueError):
            j.validate_judgment(value, ["B" + str(i) for i in range(1, 7)])

    def test_outcome_fields_and_private_paths_are_rejected(self):
        for payload in (dict(learner_internals={}), dict(scores=[.2]), dict(source="E:/repos/private"),
                        dict(note="launch_runs/semantic_afternoon/o1")):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                j._check_payload(payload)

    def test_entire_six_attempt_bank_is_required(self):
        with self.assertRaises(ValueError):
            j.blind_bank({}, entries()[:-1])

    def test_profile_must_match_primary_and_its_facts_are_pinned(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "profile.yaml"
            other = Path(directory) / "other.yaml"
            profile.write_text("profile", encoding="utf-8")
            other.write_text("other", encoding="utf-8")
            with patch.object(j, "urban_facts", return_value={"task": "fixed"}):
                identity = j.profile_identity(profile, [profile] * 6)
                self.assertEqual(identity["profile"], j.bridge.pin(profile))
                self.assertEqual(identity["task_facts_hash"], j.content_hash({"task": "fixed"}))
                with self.assertRaises(ValueError):
                    j.profile_identity(profile, [profile, other])

    def test_completed_judge_replay_checks_number_payload_and_boundary(self):
        ids = ["B" + str(i) for i in range(1, 7)]
        value = dict(schema=j.SCHEMA + ".result", judge_number=1, bank_manifest={"sha256": "bank"},
                     payload_hash="payload", learner_outcomes_seen=False, new_learner_fits=0, judgment=result())
        self.assertEqual(j.validate_completed(value, 1, {"sha256": "bank"}, "payload", ids), value)
        for change in (dict(judge_number=2), dict(payload_hash="wrong"), dict(learner_outcomes_seen=True),
                       dict(new_learner_fits=1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                j.validate_completed({**value, **change}, 1, {"sha256": "bank"}, "payload", ids)


if __name__ == "__main__":
    unittest.main()
