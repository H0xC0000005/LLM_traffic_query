"""Bounded variable-width and information-boundary checks; no real learner fitting."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban import single_candidate as candidate


def checks():
    return {k: True for k in ['warm_reversed_order', 'fresh_cache_chunking', 'warm_repeat', 'empty_queries']}


def fixture(width):
    ids = np.array([1, 4, 8, 11], dtype='<i8')
    plan = {'plan_id': 'formed-plan', 'phase': 'formed', 'reference_plan_id': 'reference',
            'source_sha256': 'formed-source', 'mapping_sha256': 'mapping',
            'columns': [f'semantic_{i}' for i in range(width)], 'versions': candidate.reference.versions(),
            'adapter_sha256': 'adapter', 'query_chunk': 4096, 'generation_record_sha256': 'generation'}
    record = {'scene_id': 'fixture', 'role': 'score', 'query_ids_sha256': candidate.reference.raw_hash(ids),
              'observations': {'xyz': {'shape': [20, 3], 'dtype': '<f4', 'sha256': 'observations'}}}
    values = np.arange(4 * width, dtype=np.float32).reshape(4, width)
    return ids, plan, record, values


def generation():
    return {'status': 'phase12_completed', 'kind': 'fresh_generation', 'generation_checkout': str(candidate.MIRROR),
            'generation_branch': 'rework_improve1', 'evaluation_checkout': str(candidate.REPO),
            'evaluation_branch': 'rework', 'context_sha256': 'context', 'template_sha256': 'template',
            'generator_source_sha256': {'runner': 'pinned'}, 'model': 'gpt-6.1-sol', 'reasoning_effort': 'high',
            'source_sha256': 'formed-source', 'mapping_sha256': 'formed-mapping',
            'max_output_tokens': 32768, 'request_timeout_seconds': 600, 'api_max_retries': 0}


class CandidateContracts(unittest.TestCase):
    def test_widths_one_seven_forty_not_a_peer_specific_32(self):
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            for width in [1, 7, 40]:
                ids, plan, record, values = fixture(width)
                meta = candidate.metadata(plan, record); path = candidate.cache_path(scratch, meta)
                result = candidate.save_cache(path, meta, ids, values, checks())
                recovered, again = candidate.read_cache(path, meta, ids)
                np.testing.assert_array_equal(recovered, values)
                self.assertEqual(result, again)
                self.assertEqual(recovered.shape, (4, width))

    def test_identical_actual_artifact_reuses_stats_values_after_correction(self):
        _, plan, record, _ = fixture(7)
        corrected = {**plan, 'phase': 'corrected', 'plan_id': 'corrected-plan'}
        self.assertEqual(candidate.metadata(plan, record), candidate.metadata(corrected, record))
        changed = {**corrected, 'source_sha256': 'changed'}
        self.assertNotEqual(candidate.metadata(plan, record), candidate.metadata(changed, record))

    def test_source_rows_payload_and_application_checks_cannot_be_silently_reused(self):
        ids, plan, record, values = fixture(7); meta = candidate.metadata(plan, record)
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            path = candidate.cache_path(scratch, meta)
            candidate.save_cache(path, meta, ids, values, checks())
            with self.assertRaisesRegex(ValueError, 'order'):
                candidate.read_cache(path, meta, ids[::-1])
            with self.assertRaisesRegex(ValueError, 'key'):
                candidate.read_cache(path, {**meta, 'source_sha256': 'other'}, ids)
            first = candidate.reference.file_sha256(path)
            candidate.save_cache(path, meta, ids, values + 1000, checks())
            self.assertEqual(first, candidate.reference.file_sha256(path))
            with np.load(path, allow_pickle=False) as page:
                data = {k: page[k] for k in page.files}
            data['matrix'][0, 0] += 1
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, 'values'):
                candidate.read_cache(path, meta, ids)
            self.assertTrue(path.exists())

    def test_no_formed_fit_and_no_corrected_second_statistics(self):
        with patch.object(candidate, 'RandomForestClassifier', side_effect=AssertionError('No learner fit')):
            with self.assertRaisesRegex(ValueError, 'sole corrected'):
                candidate.fit_worker({'phase': 'formed'}, {}, '.', '.')
        with self.assertRaisesRegex(ValueError, 'second statistics'):
            candidate.stats_worker({'phase': 'corrected'}, {}, '.', '.')

    def test_generation_record_is_fresh_and_binds_artifacts_and_checkout(self):
        record = generation()
        candidate.check_generation(record, 'formed-source', 'formed-mapping')
        for key, value in [('kind', 'replay'), ('source_sha256', 'other'), ('evaluation_branch', 'other')]:
            with self.assertRaises(ValueError):
                candidate.check_generation({**record, key: value}, 'formed-source', 'formed-mapping')

    def test_sole_correction_binds_formed_stats_and_matched_request_settings(self):
        g = generation()
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            path = Path(scratch) / 'stats.json'
            stats = {'extractor': {'sha256': g['source_sha256']}, 'mapping': {'sha256': g['mapping_sha256']},
                     'n_samples': 247827, 'baseline_features': [{'feature': k} for k in candidate.reference.BASE_COLUMNS],
                     'expert_features': [{'feature': 'context'}]}
            for key in ['baseline_stats_csv', 'expert_stats_csv', 'baseline_feature_description']:
                file = Path(scratch) / key; file.write_text('bounded fixture content\n'); stats[key] = str(file)
            path.write_text(json.dumps(stats))
            base_path = Path(scratch) / 'reference.json'; base_path.write_text('{}')
            base = {'plan_id': 'reference', 'records': [{'scene_id': 'fixture', 'role': 'score', 'query_count': 247827, 'query_ids_sha256': 'ids'}]}
            formed = {'schema': candidate.SCHEMA, 'phase': 'formed', 'source_sha256': g['source_sha256'],
                      'mapping_sha256': g['mapping_sha256'], 'reference_plan_id': 'reference', 'columns': ['context'],
                      'reference_plan': str(base_path), 'reference_plan_sha256': candidate.reference.file_sha256(base_path)}
            formed['plan_id'] = candidate.sha256(candidate.canonical(formed).encode()).hexdigest()
            formed_path = Path(scratch) / 'formed.json'; formed_path.write_text(json.dumps(formed))
            response = {'status': 'passed', 'stage': 'stats', 'plan_id': formed['plan_id'], 'reference_plan_id': 'reference',
                        'row_keys': [{'scene': 'fixture', 'role': 'score', 'queries': 247827, 'query_ids_sha256': 'ids'}],
                        'statistics': {'manifest_path': str(path)},
                        'statistics_artifact_sha256': {k: candidate.reference.file_sha256(stats[k]) for k in ['baseline_stats_csv', 'expert_stats_csv', 'baseline_feature_description']}}
            response_path = Path(scratch) / 'response.json'; response_path.write_text(json.dumps(response))
            record = {'status': 'completed', 'correction_passes': 1, 'formed_source_sha256': g['source_sha256'],
                      'formed_mapping_sha256': g['mapping_sha256'], 'source_sha256': 'corrected-source',
                      'mapping_sha256': 'corrected-mapping', 'statistics_manifest': str(path),
                      'statistics_manifest_sha256': candidate.reference.file_sha256(path),
                      'formed_plan': str(formed_path), 'formed_plan_sha256': candidate.reference.file_sha256(formed_path),
                      'statistics_response': str(response_path), 'statistics_response_sha256': candidate.reference.file_sha256(response_path),
                      'reference_plan_id': 'reference',
                      **{k: g[k] for k in ['model', 'reasoning_effort', 'max_output_tokens', 'request_timeout_seconds', 'api_max_retries']}}
            with patch.object(candidate.reference, 'load_plan', return_value=base):
                candidate.check_correction(record, g, 'corrected-source', 'corrected-mapping')
                for key, value in [('correction_passes', 2), ('formed_source_sha256', 'other'), ('model', 'other'), ('max_output_tokens', 123)]:
                    with self.assertRaises(ValueError):
                        candidate.check_correction({**record, key: value}, g, 'corrected-source', 'corrected-mapping')
                Path(stats['expert_stats_csv']).write_text('edited statistics')
                with self.assertRaisesRegex(ValueError, 'Pinned input'):
                    candidate.check_correction(record, g, 'corrected-source', 'corrected-mapping')
                stats['n_samples'] = 99; path.write_text(json.dumps(stats))
                record['statistics_manifest_sha256'] = candidate.reference.file_sha256(path)
                with self.assertRaisesRegex(ValueError, 'cohort'):
                    candidate.check_correction(record, g, 'corrected-source', 'corrected-mapping')

    def test_stats_fixture_never_reads_targets_or_trains(self):
        # Toy-only statistics exercise, deliberately unrelated to real scene arrays.
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            root = Path(scratch); src = root / 'source.py'; mapping = root / 'mapping.yaml'
            src.write_text('def extract_expert_features(*args, **kwargs): pass\n')
            mapping.write_text('- expert_id: "expert_01"\n  feature_names: ["context"]\n  feature_indices: {start: 0, end: 1}\n')
            plan = {'phase': 'formed', 'plan_id': 'toy', 'columns': ['context'], 'source': str(src), 'mapping': str(mapping),
                    'statistics_writer_sha256': 'fixture', 'pandas_version': 'fixture'}
            base = {'score_points': 3, 'plan_id': 'toy-reference', 'records': [{'role': 'score', 'scene_id': 'fixture', 'query_count': 3, 'query_ids_sha256': 'fixture'}]}
            values = np.arange(36, dtype=np.float32).reshape(3, 12)
            with patch.object(candidate, 'values_for', return_value=values), \
                 patch.object(candidate.reference, 'selected_labels', side_effect=AssertionError('Labels forbidden')), \
                 patch.object(candidate, 'RandomForestClassifier', side_effect=AssertionError('Fits forbidden')):
                result = candidate.stats_worker(plan, base, '.', root / 'stats')
            self.assertEqual(result['statistics_rows'], 3)
            self.assertFalse(result['contains_labels_rewards_predictions_scores'])
            self.assertEqual(result['learner_fits'], 0)

    def test_fixture_window_does_not_create_the_heavy_phase_clock(self):
        _, plan, _, _ = fixture(7)
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            study = candidate.bind_study(plan, scratch)
            with patch.object(candidate, 'resource_guard', return_value={'can_start': True}), \
                 patch.object(candidate, 'execute_worker', return_value={'status': 'passed', 'elapsed_seconds': .1, 'response_sha256': 'fixture'}):
                candidate.worker_call(plan, 'not-loaded-by-mock.json', study, 'qualify')
            self.assertTrue((study / 'resources/formed-qualify/budget.json').is_file())
            self.assertFalse((study / 'resources/formed/budget.json').exists())

    def test_saved_aggregation_reuses_all_five_arms_without_training(self):
        with tempfile.TemporaryDirectory(dir=candidate.REPO / 'temp_content') as scratch:
            root = Path(scratch); truth = np.array([1, 2, 2], dtype=np.uint8); predicted = np.array([1, 1, 2], dtype=np.uint8)
            label_path = root / 'labels.npy'; prediction_path = root / 'predictions.npy'; model = root / 'model.fixture'
            np.save(label_path, truth); np.save(prediction_path, predicted); model.write_text('fixture, not a real model')
            metrics = candidate.reference.counts_metrics(candidate.confusion_matrix(truth, predicted, labels=candidate.reference.CLASS_IDS))
            original_arms = {name: {'origin': 'reused', 'metrics': metrics, 'sentinel': name} for name in candidate.REUSED_ARMS}
            bundle = {'plan_id': 'ref', 'score_points': 3, 'arms': original_arms,
                      'by_scene': [{'scene': 'fixture', 'arms': {name: metrics for name in original_arms}}]}
            comparison = root / 'references.json'; comparison.write_text(json.dumps(bundle))
            plan = {'phase': 'corrected', 'plan_id': 'corrected', 'learner_width': 18,
                    'reference_comparison': str(comparison), 'reference_comparison_sha256': candidate.reference.file_sha256(comparison)}
            record = {'role': 'score', 'scene_id': 'fixture', 'label_file_sha256': candidate.reference.file_sha256(label_path),
                      'selected_labels_sha256': candidate.reference.raw_hash(truth)}
            base = {'plan_id': 'ref', 'fit_points': 4, 'dataset_root': '.', 'records': [record]}
            fitted = {'model': {'path': str(model), 'sha256': candidate.reference.file_sha256(model)}}
            scored = {'fitted_model': fitted['model'], 'predictions': {'path': str(prediction_path), 'sha256': candidate.reference.file_sha256(prediction_path)}, 'metrics': metrics}
            def response(study, config, stage): return fitted if stage == 'fit' else scored
            with patch.object(candidate, 'checked_response', side_effect=response), \
                 patch.object(candidate.reference, 'record_ids', return_value=np.array([1, 4, 8], dtype=np.int64)), \
                 patch.object(candidate.reference, 'selected_labels', return_value=(truth, label_path)), \
                 patch.object(candidate, 'RandomForestClassifier', side_effect=AssertionError('No refitting')):
                result = candidate.aggregate(plan, base, root)
            self.assertEqual(set(result['arms']), {*candidate.REUSED_ARMS, candidate.ARM})
            for name in candidate.REUSED_ARMS:
                self.assertEqual(result['arms'][name], original_arms[name])
            self.assertEqual(result['reference_refits'], 0)
            self.assertEqual(result['correction_passes'], 1)


if __name__ == '__main__':
    unittest.main()
