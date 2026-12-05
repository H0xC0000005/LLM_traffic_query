"""Urban runner/factory/controller fixtures; fake outcomes, no API or RF fit."""
from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.semanticurban.generated import load_generated
from experiments.semanticurban.data import Scene
from tests.auto_prompting import run_urban_feature_modules as runner
from tests.auto_prompting.aprompt.development_revision import GenerationRequest, RevisionProposal, OutcomeAssessment
from tests.auto_prompting.aprompt.semantic_study_state import CandidateArtifact, plain
from tests.auto_prompting.aprompt.urban_realization import materialize_candidate

ROOT=Path(__file__).resolve().parents[1]
PROFILE=ROOT/'tests/auto_prompting/templates/semanticurban.yaml'
PARENT='''import numpy as np
def extract_expert_features(points, colors, intensity, query_indices, *, cache=None):
    return points[query_indices,:1].astype(np.float32)
'''
DELTA='''import numpy as np
def apply_feature_change(points, colors, intensity, query_indices, parent_features, *, cache):
    return np.column_stack((parent_features, intensity[query_indices])).astype(np.float32)
'''


def proposal():
    return RevisionProposal(concern='A distinct admitted quantity may be absent',hypothesis='The fixture intensity adds distinct information',
        competing_explanations=('The existing input is sufficient','The additional quantity helps'),intervention='Add one intensity fixture output',
        controls=('Keep parent and protocol fixed',),gain_warrants='The complete fixture representation improved',
        no_gain_warrants='The fixture comparison does not support this addition',scope='relationship')


class Roles:
    def __init__(self):self.calls=[];self.proposals=0
    def realization_plan(self,name,request,**kwargs):
        self.calls.append(('plan',kwargs))
        return dict(operation='add',summary='Add a synthetic intensity quantity',drop_features=[],declared_changed_features=['fixture_intensity'],
            new_feature_blocks=[dict(expert_id='new',aspect='Fixture',feature_group_name='new',feature_names=['fixture_intensity'],
                dimensions=[dict(name='fixture_intensity',semantic_meaning='Recorded intensity fixture',unit='recorded',expected_scale='finite')])],topics=['fixture'],
            feature_plan=dict(responsible_topic_application='Fixture intensity',computation_strategy='Read admitted intensity',expected_outputs=[{'name':'fixture_intensity'}],
                required_observables=[dict(name='intensity',meaning='Recorded return strength',unit='recorded',source_fields=['intensity'],
                    availability='provided_scene',state_kind='none',owner='extractor',fallback_if_missing='Finite fixture inputs are required')]))
    def synthesize_delta(self,name,payload):
        self.calls.append(('code',payload))
        return dict(change_code=DELTA,required_inputs=payload['selected_plan']['feature_plan']['required_observables'],implementation_notes='Synthetic only')
    def propose(self,name,request,**kwargs):
        self.calls.append(('propose',request.to_dict()));self.proposals+=1
        return proposal() if self.proposals==1 else RevisionProposal(action='stop',reason='Fixture complete')
    def assess(self,name,request):
        self.calls.append(('assess',request.to_dict()))
        return OutcomeAssessment('Synthetic comparison only',next_action='stop')


class UrbanRunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        base=ROOT/'temp_content/milestones/semantic_modules_20261203/urban';base.mkdir(parents=True,exist_ok=True)
        self.temporary=tempfile.TemporaryDirectory(prefix='runner-fixture-',dir=base);self.addCleanup(self.temporary.cleanup)
        self.directory=Path(self.temporary.name)
        mapping={'blocks':[dict(expert_id='root',feature_names=['fixture_x'],feature_indices={'start':0,'end':1},
            dimensions=[dict(index=0,name='fixture_x',semantic_meaning='Synthetic x',expected_scale='finite')])]}
        self.parent=CandidateArtifact('urban-fixture','fixture',('fixture',),{}, {'assembled_feature_function.py':PARENT},mapping,
            provenance={'artifact_dir':str(self.directory/'root')})
        snapshot=materialize_candidate(self.parent)
        arrays={'points':np.arange(24,dtype=np.float32).reshape(8,3),'colors':np.ones((8,3),dtype=np.float32),'intensity':np.arange(8,dtype=np.float32)}
        self.arrays=arrays;self.ids=np.array([0,3,7],dtype=np.intp)
        record={'query_indices':self.ids.tolist(),'context_points':8}
        for name,value in arrays.items():
            path=self.directory/(name+'.npy');np.save(path,value,allow_pickle=False)
            record[name]={'path':str(path),'sha256':sha256(path.read_bytes()).hexdigest()}
        fixture=self.directory/'fixture.json';fixture.write_text(json.dumps({'schema_version':'semanticurban.observation_fixture.v1','scenes':[record]}))
        reference=self.directory/'reference.json';reference.write_text('{"fixture":true}')
        self.config=dict(root_candidate=str(snapshot.candidate_manifest),profile=str(PROFILE),output_dir=str(self.directory/'recipe'),shared_dir=str(self.directory/'shared'),
            reference_plan=str(reference),dataset_root=str(self.directory),construction_fixture=str(fixture),python_urban='E:/anaconda3/python.exe',python_supervisor='E:/anaconda3/python.exe',
            construction=False,development_revision=True,due_utc='2026-12-03T20:50:00+00:00',start_before_utc='2026-12-03T19:30:00+00:00')
        self.runtime=runner.UrbanModuleRuntime(self.config);self.runtime.llm=Roles();self.work=[]
        self.addCleanup(patch.stopall)
        patch.object(runner.bridge,'build_job',side_effect=self.build_job).start()
        patch.object(runner.bridge,'verify_job',side_effect=self.verify_job).start()
        patch.object(runner.bridge,'ingest_result',side_effect=self.ingest).start()
        patch.object(self.runtime,'_supervised',side_effect=self.supervised).start()

    def build_job(self,**kwargs):
        doc={key:str(kwargs[key]) for key in ('candidate_id','output_dir')}
        doc.update(extractor=runner.bridge.pin(kwargs['extractor']),mapping=runner.bridge.pin(kwargs['mapping']),
            dependencies=[runner.bridge.pin(p) for p in kwargs['dependency_files']],parent_job=kwargs.get('parent_job'),
            parent_feature_manifest=runner.bridge.pin(kwargs['parent_feature_manifest']) if kwargs.get('parent_feature_manifest') else None,
            n_fit=8,n_dev=3,split='official-development',arm='base_plus_generated',protocol_id='synthetic-urban-protocol')
        doc['evaluation_id']=runner.bridge.digest(doc)
        return doc

    def verify_job(self,job):
        for item in [job['extractor'],job['mapping'],*job['dependencies']]:runner.bridge.checked(item)
        if job.get('parent_feature_manifest'):runner.bridge.checked(job['parent_feature_manifest'])

    def ingest(self,job,result_dir=None):
        self.verify_job(job)
        payload=runner.load(Path(result_dir or job['output_dir'])/'learner_result.json')['evidence']
        for key in ('candidate_id','evaluation_id','protocol_id','n_fit','n_dev','split','arm'):
            if payload[key]!=job[key]:raise ValueError('Fixture result identity differs')
        return payload

    def supervised(self,command,folder,*,heavy,limits,job_id):
        self.work.append((heavy,job_id));folder=Path(folder)
        jobpath=Path(command[command.index('--job')+1]);job=runner.load(jobpath)
        candidate=self.runtime.candidate(job['candidate_id'])
        snapshot=self.runtime.snapshot(candidate)
        extractor=load_generated(snapshot.extractor,snapshot.mapping,snapshot.extractor_sha256,runner.bridge.file_hash(snapshot.mapping))
        values=extractor.for_scene(Scene('private-fixture',self.arrays['points'],self.arrays['colors'],self.arrays['intensity'])).transform(self.ids)
        stats={name:dict(count=3,finite=3,missing=0,mean=float(values[:,i].mean()),min=float(values[:,i].min()),max=float(values[:,i].max())) for i,name in enumerate(extractor.names)}
        if not heavy:
            output=Path(command[command.index('--output-dir')+1])
            receipt=dict(status='qualified',job={'evaluation_id':job['evaluation_id']},fixture=runner.bridge.pin(self.config['construction_fixture']),
                worker=runner.bridge.pin(ROOT/'experiments/semanticurban/qualify_semantic_candidate.py'),
                computation_evidence=dict(candidate_id=candidate.candidate_id,valid=True,queries=3,scenes=1,per_scene_queries=[3],checks=[{'fixture':True}],columns=list(extractor.names),label_access=False,learner_fits=0),
                distribution_evidence=dict(candidate_id=candidate.candidate_id,n_rows=3,population='Three actual synthetic observation queries',columns=stats))
            runner.save_exact(output/'qualification_receipt.json',receipt)
        else:
            output=Path(job['output_dir']);root=candidate.candidate_id==self.parent.candidate_id
            evidence=dict(candidate_id=candidate.candidate_id,evaluation_id=job['evaluation_id'],protocol_id=job['protocol_id'],split=job['split'],arm=job['arm'],
                metric_name='pooled_miou',direction='maximize',value=0.2 if root else 0.3,n_fit=8,n_dev=3,metric_scope='pooled 23-class development',units='fraction',value_bounds=[0,1],status='complete',
                costs={'physical_new_learner_fits':0 if root else 1,'reference_outcome_reused':root,'elapsed_seconds':1.0})
            runner.save_exact(output/'learner_result.json',{'evidence':evidence})
            runner.save_exact(output/'feature_manifest.json',{'candidate_id':candidate.candidate_id,'fixture_only':True})
            runner.save_exact(output/'feature_statistics.json',dict(candidate_id=candidate.candidate_id,evaluation_id=job['evaluation_id'],n_rows=3,population='All synthetic development observations',columns=stats))
        runner.save_exact(folder/'progress.json',dict(status='completed',returncode=0,guard=None))

    def test_build_qualification_evidence_and_parent_cache_evaluation_are_separate(self):
        selected={'selection':{'action':'select','realization_request':'Synthetic intensity'},'sources':{'private_path':'not an API input'}}
        request=GenerationRequest(self.parent,proposal())
        candidate=self.runtime.build(request,construction_result=selected)
        self.assertEqual(plain(candidate.provenance['construction']),selected)
        evidence=self.runtime.feature_evidence(candidate)
        self.assertEqual([heavy for heavy,_ in self.work],[False])
        with self.assertRaises(RuntimeError):self.runtime.job(candidate)
        rendered=json.dumps([item.to_dict() for item in evidence])
        for key in ('rmsle','private-fixture','learner_result','predictions','labels'):
            self.assertNotIn(key,rendered)
        outcome=self.runtime.evaluate(candidate)
        self.assertEqual(outcome.metric_name,'pooled_miou');self.assertEqual(outcome.value,0.3)
        self.assertNotIn('reference_outcome_reused',outcome.costs)
        self.assertNotIn('rmsle',outcome.to_dict())
        self.assertEqual(len([x for x in self.work if x[0]]),2,'Exact root zero-fit dependency plus one candidate attempt')
        job=self.runtime.job(candidate)
        self.assertEqual(job['parent_job']['candidate_id'],self.parent.candidate_id)
        self.assertTrue(Path(job['parent_feature_manifest']['path']).exists())
        before=len(self.work)
        self.assertEqual(self.runtime.recover(candidate),outcome)
        self.assertEqual(len(self.work),before)

    def test_real_named_metric_controller_runs_and_completed_resume_has_no_callbacks_or_construction(self):
        original_import=__import__
        def no_construction(name,*args,**kwargs):
            if name.endswith('semantic_construction'):raise AssertionError('3-only imported construction')
            return original_import(name,*args,**kwargs)
        with patch.object(runner,'UrbanModuleRuntime',return_value=self.runtime),patch('builtins.__import__',side_effect=no_construction),redirect_stdout(io.StringIO()):
            first=runner.execute(self.config)
            calls=len(self.runtime.llm.calls);work=len(self.work)
            second=runner.execute(self.config)
        self.assertEqual(first,second);self.assertEqual(len(self.runtime.llm.calls),calls);self.assertEqual(len(self.work),work)
        self.assertEqual(first['outcome']['metric_name'],'pooled_miou');self.assertEqual(first['outcome']['value'],0.3)
        self.assertEqual(first['decisions'][0]['disposition'],'adopt')
        self.assertNotIn('rmsle',json.dumps(first))

    def test_combined_nonrealization_is_invalid_without_new_candidate_fit_or_outer_repair(self):
        module=ModuleType('tests.auto_prompting.aprompt.semantic_construction')
        module.construct_candidate=lambda runtime,incumbent,*a,**k:incumbent
        module.finalized_construction_receipt=lambda *a,**k:{'classification':'semantic_nonrealization','disposition':'unresolved'}
        config={**self.config,'construction':True,'construction_initial':self.config['root_candidate']}
        with patch.dict(sys.modules,{module.__name__:module}),patch.object(runner,'UrbanModuleRuntime',return_value=self.runtime),redirect_stdout(io.StringIO()):
            result=runner.execute(config)
        self.assertEqual(result['decisions'][0]['disposition'],'invalid')
        self.assertNotEqual(result['decisions'][0]['disposition'],'reuse')
        self.assertEqual(len([x for x in self.work if x[0]]),1)
        self.assertFalse(any(role in {'plan','code','assess'} for role,_ in self.runtime.llm.calls))

    def test_plan_only_and_missing_budget_gate_never_initialize_runtime(self):
        path=self.directory/'config.json';path.write_text(json.dumps(self.config))
        with patch.object(runner,'UrbanModuleRuntime',side_effect=AssertionError('Plan initialized runtime')),redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(['--config',str(path),'--plan']),0)
            with patch.dict('os.environ',{},clear=True),self.assertRaises(ValueError):runner.main(['--config',str(path),'--run'])

    def test_invalid_mapping_receives_trusted_repair_diagnostic_before_code(self):
        original=self.runtime.llm.realization_plan
        def invalid(*args,**kwargs):
            plan=original(*args,**kwargs);plan['new_feature_blocks'][0]['dimensions']=[]
            return plan
        with patch.object(self.runtime.llm,'realization_plan',side_effect=invalid),self.assertRaises(runner.ContractValidationError) as caught:
            self.runtime.build(GenerationRequest(self.parent,proposal()))
        self.assertEqual(caught.exception.stage,'feature_plan')
        self.assertTrue(caught.exception.safe_issues)
        self.assertFalse(any(role=='code' for role,_ in self.runtime.llm.calls))


if __name__=='__main__':unittest.main()
