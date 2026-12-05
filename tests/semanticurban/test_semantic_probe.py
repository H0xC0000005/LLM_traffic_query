"""Actual bounded synthetic scene probes and construction-adapter replay."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban.semantic_probe import ProbeSpec, ProbeValidationError, execute_probe, fixture_sources, validate_worker_result
from experiments.semanticurban.construction_adapter import UrbanConstructionAdapter
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact

CODE='''from scipy.spatial import cKDTree
def observe(points, colors, intensity, query_indices, *, cache):
    tree=cKDTree(points)
    distances, neighbors=tree.query(points[query_indices],k=2)
    return {"nearest_distance":distances[:,1],"full_context_count":np.array([len(points)],dtype=float)}
'''


class UrbanProbeTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        records=[]
        for index in range(2):
            points=np.column_stack((np.arange(7),np.zeros(7),np.zeros(7))).astype(np.float32)
            arrays={"points":points,"colors":np.ones((7,3),dtype=np.float32)*30,"intensity":np.arange(7,dtype=np.float32)}
            record={"query_indices":[1,5],"context_points":7}
            for kind,value in arrays.items():
                path=self.root/f'{index}_{kind}.npy';np.save(path,value,allow_pickle=False)
                record[kind]={"path":str(path),"sha256":sha256(path.read_bytes()).hexdigest()}
            records.append(record)
        self.fixture=self.root/"fixture.json"
        self.fixture.write_text(json.dumps({"schema_version":"semanticurban.observation_fixture.v1","scenes":records}))
        self.spec=ProbeSpec("neighbors","Does full observed context remain available when only a few queries are requested?",CODE,max_rows=2)
        self.adapter=UrbanConstructionAdapter()
        self.config=dict(construction_fixture=str(self.fixture),python_urban="E:/anaconda3/python.exe")

    def test_actual_worker_keeps_full_context_and_only_emits_summaries(self):
        result=execute_probe(self.spec,fixture=self.fixture,output_dir=self.root/"probe")
        self.assertEqual(result['status'],'complete',result)
        self.assertEqual(result['selection']['query_count'],2)
        self.assertEqual(result['selection']['scene_count'],2)
        self.assertEqual(result['selection']['context_points'],14)
        self.assertEqual(result['observations']['nearest_distance']['statistics']['mean'],1.0)
        self.assertEqual(result['observations']['full_context_count']['statistics']['mean'],7.0)
        self.assertEqual(set(result['observations']['nearest_distance']),{'shape','dtype','statistics'})
        self.assertEqual(result['new_model_fits'],0);self.assertEqual(result['new_api_calls'],0)
        with self.assertRaises(FileExistsError):execute_probe(self.spec,fixture=self.fixture,output_dir=self.root/"probe")

    def test_adapter_contract_private_paths_and_completed_replay(self):
        sources=self.adapter.sources(self.config)
        public=self.adapter.observation_contract(sources)
        self.assertNotIn(str(self.root),json.dumps(public));self.assertNotIn('query_indices',public)
        evidence=self.adapter.execute(self.spec,sources,self.root/"adapter",SimpleNamespace())
        self.assertEqual(evidence.summary['status'],'complete',evidence)
        rendered=json.dumps(evidence.to_dict())
        for private in (str(self.root),'query_indices','scene_id','labels','predictions'):
            self.assertNotIn(private,rendered)
        with patch('experiments.semanticurban.construction_adapter.subprocess.run',side_effect=AssertionError('Completed probe reran')):
            replay=self.adapter.execute(self.spec,sources,self.root/"adapter",SimpleNamespace())
        self.assertEqual(replay.evidence_id,evidence.evidence_id)
        with self.assertRaises(ValueError):
            self.adapter.execute(ProbeSpec('neighbors','A changed question',CODE,max_rows=2),sources,self.root/'adapter',SimpleNamespace())
        unfinished=self.root/"unfinished";unfinished.mkdir();(unfinished/"started.json").write_text('{}')
        with patch('experiments.semanticurban.construction_adapter.subprocess.run',side_effect=AssertionError('Interrupted probe retried')):
            pending=self.adapter.execute(self.spec,sources,unfinished,SimpleNamespace())
        self.assertEqual(pending.summary['status'],'incomplete')

    def test_launch_failure_is_durable_and_never_automatically_retried(self):
        sources=self.adapter.sources(self.config)
        with patch('experiments.semanticurban.construction_adapter.subprocess.run',side_effect=OSError('Synthetic launch error')):
            failed=self.adapter.execute(self.spec,sources,self.root/'launch-error',SimpleNamespace())
        self.assertEqual(failed.summary['status'],'failed')
        with patch('experiments.semanticurban.construction_adapter.subprocess.run',side_effect=AssertionError('Launch retried')):
            replay=self.adapter.execute(self.spec,sources,self.root/'launch-error',SimpleNamespace())
        self.assertEqual(replay.evidence_id,failed.evidence_id)

    def test_source_identity_change_and_forbidden_label_access_rejected(self):
        sources=self.adapter.sources(self.config)
        self.fixture.write_text(self.fixture.read_text()+' ')
        with self.assertRaises(ValueError):self.adapter.execute(self.spec,sources,self.root/"changed",SimpleNamespace())
        for code in ('import os\ndef observe(points, colors, intensity, query_indices, *, cache):\n return {}',
                     'def observe(points, colors, intensity, query_indices, *, cache):\n return {"labels":points[:,0]}',
                     'def observe(points, colors, intensity, query_indices, *, cache):\n return {"x":np.load("secret")}'):
            with self.assertRaises(ProbeValidationError):ProbeSpec('bad','Bad access test',code)

    def test_input_mutation_and_unbounded_output_fail_without_rows(self):
        code='''def observe(points, colors, intensity, query_indices, *, cache):
    points[0,0]=999
    return {"x":np.array([1.0])}
'''
        result=execute_probe(ProbeSpec('mutation','Try mutation',code),fixture=self.fixture,output_dir=self.root/"mutation")
        self.assertEqual(result['status'],'failed');self.assertNotIn('observations',result)
        oversized='''def observe(points, colors, intensity, query_indices, *, cache):
    return {"x":points[:,0]}
'''
        result=execute_probe(ProbeSpec('oversized','Try excess output',oversized,max_rows=2),fixture=self.fixture,output_dir=self.root/"oversized")
        self.assertEqual(result['status'],'failed');self.assertNotIn('observations',result)

    def test_corrupted_observation_and_worker_envelope_fail_closed(self):
        source=json.loads(self.fixture.read_text())['scenes'][0]['points']['path']
        with Path(source).open('ab') as stream:stream.write(b'changed')
        result=execute_probe(self.spec,fixture=self.fixture,output_dir=self.root/"corrupt")
        self.assertEqual(result['status'],'failed')
        with self.assertRaises(ProbeValidationError):validate_worker_result({'status':'complete','raw_points':[[1,2,3]]},self.spec)

    def test_wall_guard_preserves_attempt_and_no_retry(self):
        spin='''def observe(points, colors, intensity, query_indices, *, cache):
    while True:
        pass
'''
        result=execute_probe(ProbeSpec('spin','Guard a nonterminating observer',spin,max_seconds=0.2),fixture=self.fixture,output_dir=self.root/"spin")
        self.assertEqual(result['status'],'failed');self.assertEqual(result['guard'],'wall_limit')
        self.assertTrue((self.root/'spin/started.json').is_file())
        self.assertTrue((self.root/'spin/probe_receipt.json').is_file())

    def test_actual_generic_construction_routes_array_probe_without_outcomes(self):
        from tests.auto_prompting.aprompt.semantic_construction import construct_candidate
        repo=Path(__file__).resolve().parents[2]
        short_root=repo/'temp_content/milestones/semantic_modules_20261203/urban'
        short_root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='c-fixture-',dir=short_root) as temporary:
            runtime=SimpleNamespace(directory=Path(temporary),config=self.config,construction_adapter=self.adapter)
            incumbent=CandidateArtifact('urban-fixture','fixture',('test',),{}, {'assembled_feature_function.py':'x=1\n'},{'blocks':[]})
            calls=[]
            def ask(name,instruction,payload):
                calls.append((name,instruction,payload))
                self.assertNotIn(str(self.root),json.dumps(payload))
                if name.endswith('contrast'):
                    self.assertIn('observe(points, colors, intensity, query_indices',instruction)
                    return dict(question='Which scene relationship has support?',why_consequential='Fixture distinction',surplus_role='Fixture observation',
                        alternatives=[dict(id=identity,meaning=meaning,realization='A numerical observation',observation_requirements=['Full observed scene'],support_warrants='Availability only',limits='Utility untested') for identity,meaning in [('a','Local measurement'),('b','Scene reference')]],
                        evidence_question='Does full context remain available?',probes=[self.spec.to_dict()],existing_evidence_sufficient=False,
                        probe_justification='One bounded observation is needed',question_preserved=True,preservation_rationale='Standalone fixture',incoming_question_hash='')
                summary=payload['probe_evidence'][0]['summary']
                self.assertEqual(summary['status'],'complete',summary)
                self.assertEqual(summary['selection']['query_count'],2)
                self.assertEqual(summary['selection']['context_points'],14)
                return dict(action='retain',selected_ids=[],reason='Fixture support alone does not demand a change',realization_request='',
                    support_warrants='Observed availability only',remaining_uncertainty=['No utility observed'],question_preserved=True,
                    preservation_rationale='Standalone fixture',incoming_question_hash='')
            runtime.llm=SimpleNamespace(ask=ask,facts={'task':'Synthetic observations only'})
            def forbidden(*a,**k):raise AssertionError('Construction attempted realization/learner/outcome access')
            runtime.build=runtime.evaluate=runtime.recover=forbidden
            selected=construct_candidate(runtime,incumbent,(),name='p')
            self.assertEqual(selected.candidate_id,incumbent.candidate_id)
            self.assertEqual(len(calls),2)
            selected_again=construct_candidate(runtime,incumbent,(),name='p')
            self.assertEqual(selected_again.candidate_id,selected.candidate_id)
            self.assertEqual(len(calls),2)


if __name__=='__main__':unittest.main()
