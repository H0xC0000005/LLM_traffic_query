"""Full-cohort runner contracts on bounded synthetic values; no actual learner fit."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import llmfe_scale as scale
from experiments.semanticurban.data import Scene


def fixture_metadata():
    ids = np.array([2, 5, 9, 11], dtype='<i8')
    record = {'scene_id': 'scene', 'role': 'fit', 'query_ids_sha256': scale.raw_hash(ids),
              'observations': {'xyz': {'shape': [12, 3], 'dtype': '<f4', 'sha256': 'frozen'}}}
    plan = {'plan_id': 'fixture', 'versions': scale.versions()}
    metadata = scale.peer_metadata(plan, record)
    values = np.arange(128, dtype=np.float32).reshape(4, 32)
    checks = {'warm_reversed_order': True, 'fresh_cache_chunking': True, 'warm_repeat': True}
    return ids, metadata, values, checks


class FullCohortContracts(unittest.TestCase):
    def test_scene_materialization_uses_full_context_and_reuses_cache(self):
        source = scale.REPO / 'launch_runs/semanticurban_exploration/live_pilot_20261201/20261201T125319Z_f2a4218a/jobs/semanticurban-llmfe-live/results/search/candidate-0002.py'
        if not source.is_file():
            self.skipTest('The optional frozen local peer artifact is unavailable.')
        rng = np.random.default_rng(155)
        xyz = rng.uniform(-2, 2, size=(120, 3)).astype(np.float32)
        rgb = rng.uniform(0, 255, size=xyz.shape).astype(np.float32)
        strength = np.ones(len(xyz), dtype=np.float32)
        scene = Scene('fixture', xyz, rgb, strength)
        ids = np.array([3, 19, 70, 91], dtype='<i8')
        record = {'scene_id': 'fixture', 'role': 'fit', 'query_ids_sha256': scale.raw_hash(ids),
                  'observations': {k: {'shape': list(a.shape), 'dtype': a.dtype.str, 'sha256': scale.raw_hash(a)}
                                   for k, a in [('xyz', xyz), ('rgb', rgb), ('intensity', strength)]}}
        plan = {'plan_id': 'synthetic-frozen-peer', 'versions': scale.versions(), 'peer_source': str(source), 'dataset_root': '.'}
        with tempfile.TemporaryDirectory(dir=scale.REPO / 'temp_content') as scratch, patch.object(scale, 'load_scene', return_value=scene), patch.object(scale, 'record_ids', return_value=ids):
            first = scale.worker_scene(plan, record, scratch)
            self.assertFalse(first['cache_hit'])
            self.assertTrue(first['receipt']['application_checks']['fresh_cache_chunking'])
            with patch.object(scale, 'candidate_additions', side_effect=AssertionError('No repeated feature extraction')):
                replay = scale.worker_scene(plan, record, scratch)
            self.assertTrue(replay['cache_hit'])
            self.assertEqual(first['receipt'], replay['receipt'])
            changed = xyz.copy()
            changed[0, 0] += 1  # Even a non-query context row is part of the feature identity.
            with patch.object(scale, 'load_scene', return_value=Scene('fixture', changed, rgb, strength)):
                with self.assertRaisesRegex(ValueError, 'Full scene observations changed'):
                    scale.worker_scene(plan, record, scratch)

    def test_two_exact_arm_layouts_and_forbidden_reference_refit(self):
        base = np.arange(44, dtype=np.float32).reshape(4, 11)
        current = 100 + np.arange(64, dtype=np.float32).reshape(4, 16)
        peer = 500 + np.arange(128, dtype=np.float32).reshape(4, 32)
        one = scale.arm_matrix(base, current, peer, 'base_plus_peer1')
        two = scale.arm_matrix(base, current, peer, 'base_plus_current_plus_peer1_height')
        self.assertEqual(one.shape, (4, 43))
        self.assertEqual(two.shape, (4, 32))
        np.testing.assert_array_equal(one[:, :11], base)
        np.testing.assert_array_equal(one[:, 11:], peer)
        np.testing.assert_array_equal(two[:, :11], base)
        np.testing.assert_array_equal(two[:, 11:27], current)
        np.testing.assert_array_equal(two[:, 27:], peer[:, 27:32])
        with self.assertRaisesRegex(ValueError, 'Only the two'):
            scale.arm_matrix(base, current, peer, 'base_plus_thomas')
        with self.assertRaisesRegex(ValueError, 'prohibited'):
            scale.worker_fit({}, '.', 'base_plus_generated', '.')

    def test_peer_cache_identity_values_and_resume_preserve_complete_file(self):
        ids, metadata, values, checks = fixture_metadata()
        with tempfile.TemporaryDirectory() as scratch:
            path = scale.peer_cache_path(scratch, metadata)
            receipt = scale.save_peer_cache(path, metadata, ids, values, checks)
            first_digest = scale.file_sha256(path)
            recovered, read_receipt = scale.read_peer_cache(path, metadata, ids)
            np.testing.assert_array_equal(recovered, values)
            self.assertEqual(receipt, read_receipt)
            # Re-entering an already completed scene reuses it, never overwrites it.
            again = scale.save_peer_cache(path, metadata, ids, values + 1000, checks)
            self.assertEqual(first_digest, scale.file_sha256(path))
            self.assertEqual(again, receipt)

    def test_corrupt_payload_and_swapped_rows_are_rejected_without_deletion(self):
        ids, metadata, values, checks = fixture_metadata()
        with tempfile.TemporaryDirectory() as scratch:
            path = scale.peer_cache_path(scratch, metadata)
            scale.save_peer_cache(path, metadata, ids, values, checks)
            with np.load(path, allow_pickle=False) as data:
                payload = {k: data[k] for k in data.files}
            payload['matrix'] = values.copy()
            payload['matrix'][0, 0] += 1
            np.savez(path, **payload)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                scale.read_peer_cache(path, metadata, ids)
            self.assertTrue(path.is_file())
        with tempfile.TemporaryDirectory() as scratch:
            path = scale.peer_cache_path(scratch, metadata)
            scale.save_peer_cache(path, metadata, ids, values, checks)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                scale.read_peer_cache(path, metadata, ids[::-1])
            for field, change in [('source_sha256', 'other-source'), ('versions', {}), ('observations', {})]:
                with self.assertRaisesRegex(ValueError, 'key'):
                    scale.read_peer_cache(path, {**metadata, field: change}, ids)

    def test_finite_fixed_width_and_application_checks_are_required(self):
        ids, metadata, values, checks = fixture_metadata()
        with tempfile.TemporaryDirectory() as scratch:
            path = scale.peer_cache_path(scratch, metadata)
            for damaged in [values[:, :-1], values.astype(np.float64), np.full_like(values, np.nan)]:
                with self.assertRaisesRegex(ValueError, 'interface'):
                    scale.save_peer_cache(path, metadata, ids, damaged, checks)
            with self.assertRaisesRegex(ValueError, 'application'):
                scale.save_peer_cache(path, metadata, ids, values, {**checks, 'warm_repeat': False})

    def test_row_ids_are_not_silently_resampled_sorted_or_deduplicated(self):
        for ids in [[2, 1], [1, 1], [], [-1, 1]]:
            with self.assertRaisesRegex(ValueError, 'Query IDs'):
                scale.validate_ids(ids)
        with self.assertRaisesRegex(ValueError, 'count'):
            scale.validate_ids([1, 3], 3)

    def test_batch_deadline_cumulative_limit_and_child_bound(self):
        with tempfile.TemporaryDirectory() as scratch:
            study = scale.bind_study({'plan_id': 'fixture'}, scratch)
            self.assertFalse((study / 'budget.json').exists())
            self.assertGreater(scale.remaining_budget(study), scale.BATCH_SECONDS - 5)
            seen = {}
            def bounded(request, output, **kwargs):
                seen.update(kwargs)
                return {'status': 'passed', 'elapsed_seconds': .1, 'response_sha256': 'test'}
            with patch.object(scale, 'resource_guard', return_value={'can_start': True}), patch.object(scale, 'execute_worker', bounded), patch.object(scale, 'remaining_budget', return_value=17):
                scale.run_child({'plan_id': 'fixture'}, 'plan.json', study, 'scene', record={'scene_id': 'scene'})
            self.assertEqual(seen['timeout_seconds'], 17)
            self.assertEqual(seen['memory_limit_bytes'], 3 * 2**30)
            self.assertEqual(seen['worker_command'][2:4], ['--stage', 'worker'])
            with patch.object(scale, 'resource_guard', return_value={'can_start': True}), patch.object(scale, 'remaining_budget', return_value=-.1):
                with self.assertRaisesRegex(RuntimeError, 'exhausted'):
                    scale.run_child({'plan_id': 'fixture'}, 'plan.json', study, 'fit', arm='base_plus_peer1')
            budget = json.loads((study / 'budget.json').read_text())
            budget['started_utc'] = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
            (study / 'budget.json').write_text(json.dumps(budget))
            self.assertLess(scale.remaining_budget(study), 0)

    def test_resource_queue_does_not_start_the_persistent_clock(self):
        with tempfile.TemporaryDirectory() as scratch:
            study = scale.bind_study({'plan_id': 'fixture'}, scratch)
            with patch.object(scale, 'resource_guard', return_value={'can_start': False}):
                with self.assertRaisesRegex(RuntimeError, 'no worker or budget clock'):
                    scale.run_child({'plan_id': 'fixture'}, 'plan.json', study, 'scene', record={'scene_id': 'scene'})
            self.assertFalse((study / 'budget.json').exists())

    def test_wrong_study_and_exclusive_plans_are_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            scale.bind_study({'plan_id': 'first'}, scratch)
            with self.assertRaisesRegex(ValueError, 'another plan'):
                scale.bind_study({'plan_id': 'other'}, scratch)
            path = Path(scratch) / 'frozen_plan.json'
            scale.write_json(path, {'plan_id': 'first'})
            with self.assertRaises(FileExistsError):
                scale.write_json(path, {'plan_id': 'second'})

    def test_response_is_bound_to_the_requested_arm(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            response = root / 'response.json'
            response.write_text(json.dumps({'status': 'passed', 'plan_id': 'fixture', 'arm': 'base_plus_peer1'}))
            receipt = scale.stage_receipt(root, 'score', 'base_plus_current_plus_peer1_height')
            scale.write_json(receipt, {'status': 'passed', 'plan_id': 'fixture', 'response_path': str(response),
                                       'response_sha256': scale.file_sha256(response)})
            with self.assertRaisesRegex(ValueError, 'different plan/arm'):
                scale.checked_stage_receipt({'plan_id': 'fixture'}, root, 'score', 'base_plus_current_plus_peer1_height')

    def test_metrics_roundtrip_and_both_macro_conventions(self):
        cm = np.zeros((23, 23), dtype=np.int64)
        cm[0, 0], cm[0, 1], cm[1, 1] = 1, 1, 2
        result = scale.counts_metrics(cm)
        self.assertEqual(result, json.loads(json.dumps(result)))
        self.assertEqual(result['positive_gt_class_ids'], [1, 2])
        self.assertAlmostEqual(result['miou23_absent_zero'], (1 / 2 + 2 / 3) / 23)
        self.assertAlmostEqual(result['miou_positive_gt_classes'], (1 / 2 + 2 / 3) / 2)


if __name__ == '__main__':
    unittest.main()
