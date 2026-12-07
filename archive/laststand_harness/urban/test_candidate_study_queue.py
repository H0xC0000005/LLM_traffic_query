"""Meaningful prospective-selection boundary checks; no real training."""
from pathlib import Path
import importlib.util
import unittest
from unittest.mock import patch
import tempfile,json

spec=importlib.util.spec_from_file_location('candidate_study_queue',Path(__file__).with_name('candidate_study_queue.py'))
queue=importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class ProspectivePairTests(unittest.TestCase):
    def setUp(self):
        self.schedule={'paths':[{'draw':1,'judge_pair':['b','a'],'uniform_pair':['c','a']}]}

    def test_each_pair_selects_its_own_primary_best(self):
        outcomes={key:{'miou23':value,'seed':155} for key,value in [('a',0.2),('b',0.3),('c',0.4)]}
        result=queue.select_pairs(self.schedule,outcomes)
        self.assertEqual([row['selected_candidate_id'] for row in result],['b','c'])
        self.assertEqual(result[0]['pair'],['b','a'])

    def test_exact_ties_use_lexical_id_not_pair_order(self):
        outcomes={key:{'miou23':0.2,'seed':155} for key in ('a','b','c')}
        self.assertEqual([row['selected_candidate_id'] for row in queue.select_pairs(self.schedule,outcomes)],['a','a'])

    def test_missing_primary_cannot_be_substituted_by_outside_winner(self):
        with self.assertRaisesRegex(ValueError,'Both declared primary'):
            queue.select_pairs(self.schedule,{'a':{'miou23':0.2},'outside':{'miou23':0.99}})

    def test_outside_scores_cannot_change_frozen_pairs(self):
        outcomes={key:{'miou23':value} for key,value in [('a',0.2),('b',0.3),('c',0.4),('outside',0.99)]}
        result=queue.select_pairs(self.schedule,outcomes)
        self.assertEqual([row['selected_candidate_id'] for row in result],['b','c'])

    def test_changed_plan_pin_is_refused(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'plan.json';path.write_text('{}')
            pin=queue.evaluate.pin(path);path.write_text('{"changed":true}')
            with self.assertRaises(ValueError): queue.evaluate.checked(pin)

    def test_complete_scheduler_resumes_and_obeys_all_stage_barriers(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);execution=root/'execution';execution.mkdir()
            keys=[f'{variant}_draw{draw:02d}' for draw in (1,2,3)
                  for variant in ('ordinary','contrast','semantic_cases','outcome_cases')]
            paths=[]
            for draw in (1,2,3):
                suffix=f'_draw{draw:02d}'
                paths.append({'draw':draw,
                    'judge_pair':(['ordinary'+suffix,'semantic_cases'+suffix] if draw<3 else ['outcome_cases'+suffix,'semantic_cases'+suffix]),
                    'uniform_pair':(['contrast'+suffix,'ordinary'+suffix] if draw<3 else ['ordinary'+suffix,'outcome_cases'+suffix])})
            primary=[]
            for row in paths:
                primary.extend(dict.fromkeys(row['judge_pair']+row['uniform_pair']))
            schedule_path=root/'schedule.json';schedule_path.write_text(json.dumps({'paths':paths}))
            ref=root/'references.json';ref.write_text(json.dumps({'status':'completed'}))
            sealed_path=root/'sealed.json';sealed_path.write_text('{}')
            sealed={'schedule':queue.evaluate.pin(schedule_path),'reference_status':str(ref),
                    'candidates':[{'candidate_id':key} for key in keys], 'seeds':[155,156,157,158],
                    'primary_order':primary,'guard_limits':{}}
            outcomes={};trace=[]
            def outcome(item,seed):return outcomes.get((item['candidate_id'],seed))
            def execute(item,seed,state):
                key=item['candidate_id'];trace.append((key,seed))
                value={'ordinary':0.4,'contrast':0.1,'semantic_cases':0.3,'outcome_cases':0.2}[key.rsplit('_draw',1)[0]]
                score_path=root/f'{key}-{seed}.json';score_path.write_text(json.dumps({'miou23':value}))
                outcomes[(key,seed)]={'candidate_id':key,'seed':seed,'miou23':value,'score':queue.evaluate.pin(score_path)}
                return True
            with patch.multiple(queue,EXECUTION=execution,STATE=root/'status.json',SEALED=sealed_path), \
                 patch.object(queue,'load_frozen',return_value=sealed), \
                 patch.object(queue,'readiness',return_value={'qualified':True}), \
                 patch.object(queue,'completed_score',side_effect=outcome), \
                 patch.object(queue,'execute',side_effect=execute), \
                 patch.object(queue,'stopped',return_value=False):
                self.assertEqual(queue.run_study(),0)
                initial_trace=trace.copy()
                self.assertEqual(queue.run_study(),0)
                self.assertEqual(trace,initial_trace,'Resume must not schedule a duplicate fit.')
            self.assertEqual(len(trace),48)
            self.assertEqual(len(set(trace)),48)
            self.assertEqual(set(trace[:9]),{(key,155) for key in primary})
            winners=json.loads((execution/'PAIR_WINNERS.json').read_text())
            selected={row['selected_candidate_id'] for row in winners['winners']}
            count=len(selected)*3
            self.assertEqual(set(trace[9:9+count]),{(key,seed) for key in selected for seed in (156,157,158)})
            self.assertFalse(winners['confirmation_outcomes_used'])
            self.assertFalse(winners['audit_outcomes_used'])

    def test_idle_general_prep_excludes_owned_bounded_program_and_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'canonical_feature').mkdir();(root/'PROGRAM_PREPARATION_CLAIMS').mkdir()
            (root/'canonical_feature/LANE_1_STATUS.json').write_text(json.dumps({'status':'running','candidate_id':'outcome_cases_draw03'}))
            (root/'PROGRAM_PREPARATION_CLAIMS/semantic_cases_draw03.lock').write_text('held')
            keys=['outcome_cases_draw03','semantic_cases_draw03','ordinary_draw03']
            sealed={'primary_order':keys};by_id={key:{'candidate_id':key} for key in keys}
            with patch.multiple(queue,HERE=root,STATE=root/'state.json'), \
                 patch.object(queue,'readiness',return_value=None), \
                 patch.object(queue.subprocess,'call',return_value=0) as call:
                self.assertTrue(queue.idle_primary_preparation(sealed,by_id,{}))
                self.assertEqual(call.call_args.args[0][-1],'ordinary_draw03')
                self.assertIn('general_feature_window.py',call.call_args.args[0][1])


if __name__=='__main__':unittest.main()
