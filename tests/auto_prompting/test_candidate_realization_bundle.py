"""Small executable parent/delta fixtures; no learner, API or cohort I/O."""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

import pandas as pd
from pandas.testing import assert_frame_equal

from aprompt.candidate_realization import (
    RealizationSpec, mapping_columns, materialize_candidate, realize_candidate, safe_bundle_path,
)
from aprompt.semantic_study_state import CandidateArtifact
from aprompt.development_revision import RevisionController, RevisionPolicy, RevisionProposal
from aprompt.semantic_study_state import EvaluationEvidence, ModuleFlags, QualificationEvidence


PARENT = '''import importlib.util
from pathlib import Path
import pandas as pd

def extract_expert_features(frame, *, cache, mode, label_col="meter_reading", exclude_building_id=True):
    source = Path(__file__).parent / "helpers" / "scale.py"
    spec = importlib.util.spec_from_file_location("fixture_local_helper", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if mode == "fit_transform":
        cache["parent_state"] = {"center": float(frame["x"].mean())}
    center = cache["parent_state"]["center"]
    return pd.DataFrame({"stable": module.scale(frame["x"]).astype("float32"),
                         "old": frame["x"].astype("float64") - center}, index=frame.index)
'''

ADD = '''def apply_feature_change(frame, parent_features, *, cache, mode, label_col="meter_reading", exclude_building_id=True):
    if mode == "fit_transform":
        cache["center"] = float(frame["x"].mean())
        cache["parent_state"] = {"isolated_poison": True}
    calendar = cache["provided_context"]["calendar"]
    parent_features["new"] = frame["x"] + cache["center"] + float(calendar["IsHoliday"].mean())
    return parent_features
'''

RETAIN = '''def apply_feature_change(frame, parent_features, *, cache, mode, label_col="meter_reading", exclude_building_id=True):
    return parent_features
'''

CALENDAR = {"name": "common_calendar", "kind": "calendar", "format": "dataframe",
            "columns": ["timestamp", "IsHoliday"], "cache_path": ["provided_context", "calendar"]}


def mapping(names):
    return [{"expert_id": "fixture", "aspect": "test collection",
             "feature_indices": {"start": 0, "end": len(names)}, "feature_names": list(names)}] if names else []


def parent():
    return CandidateArtifact(task_id="ashrae", profile_id="fixture", topics=("original",),
        plans={"original": {"features": ["stable", "old"]}},
        code={"assembled_feature_function.py": PARENT, "helpers/scale.py": "def scale(x):\n    return 2 * x\n"},
        feature_mapping={"blocks": mapping(("stable", "old"))}, runtime_bindings={"bindings": []},
        observation_provenance={"permitted": "fixed task covariates"}, provenance={"archive": "fixture"})


def add_spec(**overrides):
    values = dict(operation="add", change_code=ADD, output_mapping=mapping(("stable", "old", "new")),
                  declared_changed_features=("new",), topics=("original", "new relationship"),
                  context_bindings=(CALENDAR,))
    values.update(overrides)
    return RealizationSpec(**values)


def cache():
    return {"provided_context": {"calendar": pd.DataFrame({
        "timestamp": pd.to_datetime(["2016-01-01", "2016-01-02"]), "IsHoliday": [0, 1]})}}


def frame(target=True):
    data = pd.DataFrame({"x": [1., 2., 4.]}, index=[15, 20, 80])
    if target:
        data["meter_reading"] = [100., 900., 30.]
    return data


def load(snapshot):
    spec = importlib.util.spec_from_file_location("fixture_" + snapshot.extractor_sha256, snapshot.extractor)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.extract_expert_features


class CandidateRealizationBundleTests(unittest.TestCase):
    def test_add_preserves_parent_source_columns_and_top_cache_with_fixed_context(self):
        original = parent()
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(original, add_spec(), artifact_dir=directory, provenance={"call_id": "fixture"})
            self.assertEqual(made.code["parent/assembled_feature_function.py"], PARENT)
            self.assertEqual(made.code["parent/helpers/scale.py"], original.code["helpers/scale.py"])
            self.assertEqual(made.topics, ("original", "new relationship"))
            snapshot = materialize_candidate(made)
            extract = load(snapshot)
            state = cache()
            supplied = state["provided_context"]["calendar"]
            supplied_before = supplied.copy(deep=True)
            observations = frame()
            observations_before = observations.copy(deep=True)
            fit = extract(observations, cache=state, mode="fit_transform")
            self.assertEqual(list(fit), ["stable", "old", "new"])
            self.assertEqual(state["parent_state"], {"center": 7 / 3})
            delta_state = state[made.provenance["realization"]["delta_namespace"]]["delta_cache"]
            self.assertEqual(delta_state["parent_state"], {"isolated_poison": True})
            self.assertIsNot(delta_state["provided_context"]["calendar"], supplied)
            assert_frame_equal(supplied, supplied_before)
            assert_frame_equal(observations, observations_before)
            expected = pd.DataFrame({"stable": (2 * observations["x"]).astype("float32"),
                                     "old": observations["x"] - 7 / 3}, index=observations.index)
            assert_frame_equal(fit[["stable", "old"]], expected)
            transformed = extract(frame(False), cache=state, mode="transform")
            assert_frame_equal(fit, transformed)
            self.assertEqual(state["parent_state"], {"center": 7 / 3})
            assert_frame_equal(supplied, supplied_before)

    def test_replace_and_remove_allow_feature_width_and_topic_changes(self):
        root = parent()
        replace_code = RETAIN.replace("return parent_features", 'parent_features["other"] = frame["x"] ** 2\n    return parent_features')
        for operation, code, names, changed in (
            ("replace", replace_code, ("stable", "other"), ("old", "other")),
            ("remove", RETAIN, ("stable",), ("old",)),
        ):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as directory:
                spec = RealizationSpec(operation, code, mapping(names), changed, drop_features=("old",),
                                       topics=("reopened collection",), plans={"new scope": {"operation": operation}})
                made = realize_candidate(root, spec, artifact_dir=directory)
                extract = load(materialize_candidate(made))
                output = extract(frame(), cache={}, mode="fit_transform")
                self.assertEqual(tuple(output), names)
                self.assertEqual(made.topics, ("reopened collection",))
                self.assertEqual(made.plans["new scope"]["operation"], operation)
                self.assertEqual(output["stable"].dtype, "float32")

    def test_same_name_replace_and_nested_parent_bundles(self):
        root = parent()
        with tempfile.TemporaryDirectory() as directory:
            first = realize_candidate(root, add_spec(), artifact_dir=Path(directory) / "first")
            materialize_candidate(first)
            change = RETAIN.replace("return parent_features", 'parent_features["old"] = parent_features["old"] + 1\n    return parent_features')
            second = realize_candidate(first, RealizationSpec("replace", change,
                mapping(("stable", "old", "new")), ("old",)), artifact_dir=Path(directory) / "second")
            self.assertEqual(second.code["parent/parent/helpers/scale.py"], root.code["helpers/scale.py"])
            second_extract = load(materialize_candidate(second))
            state = cache()
            output = second_extract(frame(), cache=state, mode="fit_transform")
            self.assertEqual(output["old"].tolist(), (frame()["x"] - 7 / 3 + 1).tolist())
            self.assertEqual(len([key for key in state if key.startswith("__semantic_delta_")]), 2)
            assert_frame_equal(output, second_extract(frame(False), cache=state, mode="transform"))

    def test_undeclared_value_or_dtype_change_is_rejected(self):
        for replacement in ('parent_features["stable"] = parent_features["stable"] + 1',
                            'parent_features["stable"] = parent_features["stable"].astype("float64")'):
            with self.subTest(replacement=replacement), tempfile.TemporaryDirectory() as directory:
                code = RETAIN.replace("return parent_features", replacement + '\n    parent_features["new"] = 1\n    return parent_features')
                made = realize_candidate(parent(), add_spec(change_code=code, context_bindings=()), artifact_dir=directory)
                with self.assertRaisesRegex(ValueError, "undeclared parent feature"):
                    load(materialize_candidate(made))(frame(), cache={}, mode="fit_transform")

    def test_schema_and_row_alignment_are_checked(self):
        for statement, message in (
            ('return parent_features.iloc[::-1]', "aligned DataFrame"),
            ('return parent_features[["old", "stable"]]', "full frozen feature mapping"),
            ('return None', "full final feature DataFrame"),
        ):
            with self.subTest(statement=statement), tempfile.TemporaryDirectory() as directory:
                spec = RealizationSpec("replace", RETAIN.replace("return parent_features", statement),
                                       mapping(("stable", "old")), ("old",))
                made = realize_candidate(parent(), spec, artifact_dir=directory)
                with self.assertRaisesRegex((ValueError, TypeError), message):
                    load(materialize_candidate(made))(frame(), cache={}, mode="fit_transform")

    def test_transform_needs_exact_fit_state_and_never_initializes_from_query(self):
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(parent(), add_spec(), artifact_dir=directory)
            extract = load(materialize_candidate(made))
            empty_state = cache()
            original_keys = set(empty_state)
            with self.assertRaisesRegex(ValueError, "completed fit state"):
                extract(frame(False), cache=empty_state, mode="transform")
            self.assertEqual(set(empty_state), original_keys)
            trained_state = cache()
            extract(frame(), cache=trained_state, mode="fit_transform")
            with self.assertRaisesRegex(ValueError, "fresh stage state"):
                extract(frame(), cache=trained_state, mode="fit_transform")
            with self.assertRaisesRegex(ValueError, "must not contain targets"):
                extract(frame(), cache=trained_state, mode="transform")

    def test_context_missing_drift_or_local_mutation_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(parent(), add_spec(), artifact_dir=Path(directory) / "ordinary")
            extract = load(materialize_candidate(made))
            with self.assertRaisesRegex(ValueError, "Missing fixed caller context"):
                extract(frame(), cache={}, mode="fit_transform")
            state = cache()
            extract(frame(), cache=state, mode="fit_transform")
            state["provided_context"]["calendar"].loc[0, "IsHoliday"] = 1
            with self.assertRaisesRegex(ValueError, "changed after fitting"):
                extract(frame(False), cache=state, mode="transform")
            malicious = ADD.replace('calendar = cache["provided_context"]["calendar"]',
                                    'calendar = cache["provided_context"]["calendar"]\n    calendar.loc[0, "IsHoliday"] = 9')
            altered = realize_candidate(parent(), add_spec(change_code=malicious), artifact_dir=Path(directory) / "mutated")
            original = cache()
            supplied = deepcopy(original["provided_context"]["calendar"])
            with self.assertRaisesRegex(ValueError, "mutated fixed supplied context"):
                load(materialize_candidate(altered))(frame(), cache=original, mode="fit_transform")
            assert_frame_equal(original["provided_context"]["calendar"], supplied)

    def test_inner_and_outer_fitted_state_are_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(parent(), add_spec(), artifact_dir=directory)
            extract = load(materialize_candidate(made))
            inner, outer = cache(), cache()
            extract(frame(), cache=inner, mode="fit_transform")
            outer_data = frame().assign(x=[10., 20., 40.])
            extract(outer_data, cache=outer, mode="fit_transform")
            self.assertEqual(inner["parent_state"]["center"], 7 / 3)
            self.assertEqual(outer["parent_state"]["center"], 70 / 3)
            self.assertNotEqual(extract(frame(False), cache=inner, mode="transform")["new"].tolist(),
                                extract(frame(False), cache=outer, mode="transform")["new"].tolist())

    def test_parent_fit_flag_and_stateless_interfaces(self):
        for source in (
            'import pandas as pd\ndef extract_expert_features(frame, *, cache, fit):\n    cache["parent_fit_flag"] = fit\n    return pd.DataFrame({"stable": frame["x"].astype("float32"), "old": frame["x"]}, index=frame.index)\n',
            'import pandas as pd\ndef extract_expert_features(frame):\n    assert "meter_reading" not in frame\n    return pd.DataFrame({"stable": frame["x"].astype("float32"), "old": frame["x"]}, index=frame.index)\n',
        ):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                base = parent().to_dict()
                base["code"]["assembled_feature_function.py"] = source
                base.pop("candidate_id")
                base.pop("transformation_id")
                made = realize_candidate(CandidateArtifact.from_dict(base), RealizationSpec(
                    "remove", RETAIN, mapping(("stable",)), ("old",), drop_features=("old",)), artifact_dir=directory)
                extract = load(materialize_candidate(made))
                state = {}
                result = extract(frame(), cache=state, mode="fit_transform")
                assert_frame_equal(result, extract(frame(False), cache=state, mode="transform"))

    def test_full_snapshot_is_immutable_and_pins_all_nested_source_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(parent(), add_spec(), artifact_dir=directory)
            snapshot = materialize_candidate(made)
            self.assertEqual(snapshot, materialize_candidate(made))
            manifest = json.loads(snapshot.manifest.read_text())
            self.assertEqual(json.loads(snapshot.mapping.read_text()), mapping(("stable", "old", "new")))
            self.assertEqual(len(snapshot.dependency_files), len(made.code))
            for path in snapshot.dependency_files:
                name = path.relative_to(snapshot.root).as_posix()
                self.assertEqual(manifest["files"][name]["sha256"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(CandidateArtifact.load(snapshot.candidate_manifest).candidate_id, made.candidate_id)
            with self.assertRaisesRegex(ValueError, "destination differs"):
                materialize_candidate(made, Path(directory) / "elsewhere")
            (snapshot.root / "parent" / "helpers" / "scale.py").write_text("# changed parent")
            with self.assertRaisesRegex(ValueError, "differs from the frozen artifact"):
                materialize_candidate(made)

    def test_paths_mapping_and_context_declarations_are_bounded(self):
        for name in ("../escape.py", "C:/escape.py", "/escape.py", "a\\b.py", "a/../b.py", "a//b.py", "./b.py",
                     "NUL.py", "child/COM1.py", "a.py.", "a.py "):
            with self.subTest(name=name), self.assertRaises(ValueError):
                safe_bundle_path(name)
        with self.assertRaises(ValueError):
            mapping_columns([{"feature_indices": {"start": 1, "end": 2}, "feature_names": ["x"]}])
        for binding in ({**CALENDAR, "cache_path": ["new_unapproved_namespace", "calendar"]},
                        {**CALENDAR, "columns": ["timestamp", "IsHoliday", "meter_reading"]},
                        {**CALENDAR, "kind": "target_history"}):
            with self.subTest(binding=binding), self.assertRaises(ValueError):
                add_spec(context_bindings=(binding,))
        with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "declared changed"):
            realize_candidate(parent(), RealizationSpec("replace", RETAIN, mapping(("stable", "new")),
                                                       ("new",)), artifact_dir=directory)

    def test_parent_binding_union_preserves_existing_paths_and_rejects_conflict(self):
        original = parent().to_dict()
        original.pop("candidate_id")
        original.pop("transformation_id")
        original["runtime_bindings"] = {"bindings": [CALENDAR], "provenance": {"parent": "fixed"}}
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(CandidateArtifact.from_dict(original), add_spec(), artifact_dir=directory)
            self.assertEqual(len(made.runtime_bindings["bindings"]), 1)
            self.assertEqual(made.runtime_bindings["provenance"]["parent"], "fixed")
            original["runtime_bindings"]["bindings"] = [{**CALENDAR, "columns": ["timestamp"]}]
            with self.assertRaisesRegex(ValueError, "conflicts"):
                realize_candidate(CandidateArtifact.from_dict(original), add_spec(), artifact_dir=directory)

    def test_runtime_binding_source_hash_identifies_new_wrapper_not_parent(self):
        original = parent().to_dict()
        original.pop("candidate_id")
        original.pop("transformation_id")
        old_hash = sha256(PARENT.encode("utf-8")).hexdigest()
        original["runtime_bindings"] = {"extractor_sha256": old_hash, "bindings": [CALENDAR],
                                        "provenance": {"parent": "fixed"}}
        source = CandidateArtifact.from_dict(original)
        with tempfile.TemporaryDirectory() as directory:
            made = realize_candidate(source, add_spec(), artifact_dir=directory)
            expected = sha256(made.code["assembled_feature_function.py"].encode("utf-8")).hexdigest()
            self.assertNotEqual(old_hash, expected)
            self.assertEqual(made.runtime_bindings["extractor_sha256"], expected)
            self.assertEqual(source.runtime_bindings["extractor_sha256"], old_hash)
            self.assertEqual(made.runtime_bindings["bindings"], source.runtime_bindings["bindings"])
            self.assertEqual(made.runtime_bindings["provenance"], source.runtime_bindings["provenance"])
            snapshot = materialize_candidate(made)
            self.assertEqual(snapshot.extractor_sha256, expected)
            self.assertEqual(json.loads(snapshot.context_bindings.read_text())["extractor_sha256"], expected)

    def test_module3_uses_ordinary_factory_with_module2_and_api_imports_disabled(self):
        root = parent()
        calls = []
        snapshots = {}
        prospective = RevisionProposal(concern="Existing collection omits a distinguishable relationship.",
            hypothesis="The additional relationship may supply complementary information.",
            competing_explanations=("It may be redundant.", "It may be complementary."),
            intervention="Add the declared new feature; preserve stable and old exactly.",
            controls=("Same complete parent, observations and recipient.",),
            gain_warrants="Conditional complete-candidate support.",
            no_gain_warrants="Retain the collection; mechanism remains unresolved.")
        def evidence(item, score):
            return EvaluationEvidence(item.candidate_id, "eval-" + item.candidate_id,
                "fixture-protocol", "development", "baseline_plus", score, 3, 3)
        with tempfile.TemporaryDirectory() as directory:
            def generate(request):
                calls.append("generate")
                made = realize_candidate(request.incumbent, add_spec(), artifact_dir=Path(directory) / "candidate")
                snapshots[made.candidate_id] = materialize_candidate(made)
                return made
            def qualify(item, proposal):
                calls.append("qualify")
                extractor = load(snapshots[item.candidate_id])
                state = cache()
                fitted = extractor(frame(), cache=state, mode="fit_transform")
                assert_frame_equal(fitted, extractor(frame(False), cache=state, mode="transform"))
                return QualificationEvidence(item.candidate_id, True, True, checks=("bounded fixture",),
                                             actual_difference=proposal.intervention)
            def evaluate(item):
                calls.append("evaluate-aggregate-fixture")
                return evidence(item, 0.4)
            with patch.dict(sys.modules, {"aprompt.semantic_construction": None, "aprompt.llm": None, "openai": None}):
                result = RevisionController(Path(directory) / "study", proposer=lambda request: prospective,
                    generator=generate, qualifier=qualify, evaluator=evaluate,
                    flags=ModuleFlags(construction=False, development_revision=True),
                    policy=RevisionPolicy(max_opportunities=1)).run(root, evidence(root, 0.5))
            self.assertEqual(calls, ["generate", "qualify", "evaluate-aggregate-fixture"])
            self.assertEqual(result.decisions[0].disposition, "adopt")
            self.assertEqual(result.selected.parent_id, root.candidate_id)


if __name__ == "__main__":
    unittest.main()
