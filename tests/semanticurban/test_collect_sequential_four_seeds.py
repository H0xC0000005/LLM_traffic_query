"""Countercases for saved-evidence table units, completeness and sign rules."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from experiments.semanticurban import collect_sequential_four_seeds as c


class FourSeedCollectionTests(unittest.TestCase):
    def test_exact_four_paired_seeds_are_required(self):
        refs={seed:.25 for seed in c.SEEDS}
        for values in ({155:.26}, {**refs,159:.26}):
            with self.assertRaises(ValueError):c.summarize(values,refs)

    def test_fraction_values_become_percentage_point_gains(self):
        result=c.summarize({seed:.27 for seed in c.SEEDS},{seed:.25 for seed in c.SEEDS})
        self.assertAlmostEqual(result['mean_miou'],.27)
        self.assertAlmostEqual(result['mean_gain_points'],2)
        self.assertAlmostEqual(result['min_gain_points'],2)
        self.assertEqual(result['positive_seeds'],4)

    def test_negative_and_tied_seeds_are_not_dropped(self):
        result=c.summarize(dict(zip(c.SEEDS,(.26,.24,.25,.2500001))),{seed:.25 for seed in c.SEEDS})
        self.assertEqual((result['positive_seeds'],result['tied_seeds'],result['negative_seeds']),(1,2,1))
        self.assertEqual(len(result['seeds']),4)
        self.assertLess(result['min_gain_points'],0)

    def test_nonfinite_or_percent_form_scores_are_rejected(self):
        for value in (float('nan'),float('inf'),27,-.1):
            with self.assertRaises(ValueError):c.summarize({seed:value for seed in c.SEEDS},{seed:.25 for seed in c.SEEDS})

    def test_matching_by_seed_is_not_average_of_unpaired_references(self):
        values=dict(zip(c.SEEDS,(.2,.3,.4,.5)));refs=dict(zip(c.SEEDS,(.1,.2,.3,.4)))
        rows=c.summarize(values,refs)['seeds']
        self.assertTrue(all(abs(row['gain_points']-10)<1e-12 for row in rows))
        self.assertEqual([row['seed'] for row in rows],list(c.SEEDS))

    def test_saved_repeat_must_match_both_matrix_and_target_manifest(self):
        inputs=dict(matrix_sha256=dict(candidate=dict(fit='matrix-fit',score='matrix-score')),
                    target_sha256=dict(fit='target-fit',score='target-score'))
        valid=dict(candidate_id='candidate',matrix_sha256=inputs['matrix_sha256']['candidate'],
                   target_sha256=inputs['target_sha256'])
        c.check_repeat_input(valid,inputs)
        for change in (dict(matrix_sha256=dict(fit='other',score='matrix-score')),
                       dict(target_sha256=dict(fit='other',score='target-score')),
                       dict(candidate_id='other')):
            with self.subTest(change=change),self.assertRaisesRegex(ValueError,'matrix/target'):
                c.check_repeat_input({**valid,**change},inputs)

    def test_actual_collector_stops_at_incomplete_or_guarded_batch_before_result_readers(self):
        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            primary=dict(schema=c.r.study.SCHEMA+'.collection',status='complete',
                         reference=dict(candidate_id=c.r.study.PARENT_ID))
            spec=dict(output_dir=str(folder),repeat_spec_id='fixed')
            for summary_status,progress in [
                ('pending',dict(status='completed',returncode=0,guard=None)),
                ('complete',dict(status='running',returncode=None,guard=None)),
                ('complete',dict(status='completed',returncode=0,guard='resource limit')),
                ('complete',dict(status='completed',returncode=1,guard=None))]:
                files={'primary.json':primary,'spec.json':spec,
                       'summary.json':dict(status=summary_status,repeat_spec_id='fixed'),
                       'progress.json':progress}
                with self.subTest(summary=summary_status,progress=progress), \
                     patch.object(c,'load',side_effect=lambda path:files[Path(path).name]), \
                     patch.object(c.r,'verify_spec',side_effect=AssertionError('Premature historical/source verification')) as verifier, \
                     patch.object(c.r.repeat,'_saved_repeat',side_effect=AssertionError('Premature repeat outcome read')) as saved, \
                     patch.object(c.b,'ingest_result',side_effect=AssertionError('Premature primary outcome read')) as primary_reader, \
                     self.assertRaisesRegex(ValueError,'successfully supervised'):
                    c.collect(folder/'primary.json',folder/'spec.json')
                verifier.assert_not_called();saved.assert_not_called();primary_reader.assert_not_called()


if __name__=='__main__':unittest.main()
