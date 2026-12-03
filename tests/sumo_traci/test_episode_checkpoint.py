"""Bounded state/I/O checks; no SUMO episode or learner study."""
from dataclasses import dataclass
from pathlib import Path
import copy
import json
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import libsumo  # preserve the installed Windows import order before Torch
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'tests/sumo_traci'))
import episode_checkpoint as module


@dataclass
class TinyAgent:
    state_dim: int = 2
    action_dim: int = 1
    seed: int = 7

    def __post_init__(self):
        torch.manual_seed(self.seed)
        self.model = torch.nn.Linear(self.state_dim, self.action_dim)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=.01)
        self._update_idx = 0


class Components(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def payload(self):
        return {'format': module.FORMAT, 'next_episode': 2,
                'configuration': {'arguments': {'episodes': 4, 'gamma': .99,
                    'save_dir': 'first', 'tb_logdir': 'first', 'checkpoint_every': 50,
                    'resume_from': None, 'sumocfg': 'first'},
                    'sources': {'test': {'path':'a', 'sha256':'same'}},
                    'torch':torch.__version__, 'numpy':np.__version__}}

    def test_atomic_round_trip_and_snapshot_does_not_draw_rng(self):
        random.seed(10); np.random.seed(10); torch.manual_seed(10)
        initial = module.capture_rng()
        module.save_checkpoint(self.root/'latest.pt', self.payload())
        observed = (random.random(), np.random.random(), torch.rand(2))
        module.restore_rng(initial)
        expected = (random.random(), np.random.random(), torch.rand(2))
        self.assertEqual(observed[:2], expected[:2])
        self.assertTrue(torch.equal(observed[2], expected[2]))
        self.assertEqual(module.load_checkpoint(self.root/'latest.pt')['next_episode'], 2)

    def test_failed_replace_preserves_previous_complete_checkpoint(self):
        target = self.root/'latest.pt'
        module.save_checkpoint(target, self.payload())
        original = target.read_bytes()
        new = self.payload(); new['next_episode'] = 3
        with patch.object(module.os, 'replace', side_effect=PermissionError('reader lock')), \
                patch.object(module.time, 'sleep'):
            with self.assertRaises(PermissionError):
                module.save_checkpoint(target,new)
        self.assertEqual(target.read_bytes(),original)
        self.assertEqual(module.load_checkpoint(target)['next_episode'],2)
        self.assertTrue(list(self.root.glob('.*pending.*')))

    def test_transient_replace_retries_without_rewriting_old_file(self):
        real = module.os.replace; calls=[]
        def replace(source,target):
            calls.append(1)
            if len(calls)<3: raise PermissionError('transient')
            return real(source,target)
        with patch.object(module.os,'replace',side_effect=replace), patch.object(module.time,'sleep'):
            module.save_checkpoint(self.root/'latest.pt',self.payload())
        self.assertEqual(len(calls),3)
        self.assertEqual(module.load_checkpoint(self.root/'latest.pt')['next_episode'],2)

    def test_resume_allows_new_output_paths_but_rejects_setting_or_source_change(self):
        payload=self.payload(); new=copy.deepcopy(payload['configuration'])
        new['arguments'].update(save_dir='next',tb_logdir='next',resume_from='latest.pt',
                                checkpoint_every=1,sumocfg='copy')
        module.validate_resume(payload,new)
        new['sources']['test']['path']='new-copy-with-identical-bytes'
        module.validate_resume(payload,new)
        for key,value in [('gamma',.98),('episodes',1),('episodes',6)]:
            changed=copy.deepcopy(new); changed['arguments'][key]=value
            with self.assertRaises(ValueError):module.validate_resume(payload,changed)
        changed=copy.deepcopy(new);changed['sources']['test']['sha256']='different'
        with self.assertRaises(ValueError):module.validate_resume(payload,changed)

    def test_model_optimizer_schedule_and_rng_round_trip(self):
        agent=TinyAgent()
        loss=agent.model(torch.ones(3,2)).square().mean();loss.backward();agent.opt.step()
        agent._update_idx=9
        records=module.capture_agents({'J4':agent});rng=module.capture_rng()
        module.save_checkpoint(self.root/'latest.pt',{'format':module.FORMAT,'agents':records,'rng':rng})
        expected=(random.random(),np.random.random(),torch.rand(3))
        state=module.load_checkpoint(self.root/'latest.pt')
        recovered=module.restore_agents(state['agents'],TinyAgent)['J4']
        module.restore_rng(state['rng'])
        actual=(random.random(),np.random.random(),torch.rand(3))
        self.assertEqual(recovered._update_idx,9)
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(agent.model.parameters(),recovered.model.parameters())))
        self.assertEqual(recovered.opt.state_dict()['param_groups'],agent.opt.state_dict()['param_groups'])
        self.assertEqual(actual[:2],expected[:2]);self.assertTrue(torch.equal(actual[2],expected[2]))
        for key,item in agent.opt.state_dict()['state'].items():
            for field,value in item.items():
                self.assertTrue(torch.equal(value,recovered.opt.state_dict()['state'][key][field]))

    def test_configuration_is_saved_before_training_and_not_overwritten(self):
        path=module.save_configuration(self.root, self.payload()['configuration'])
        self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['arguments']['gamma'],.99)
        with self.assertRaises(FileExistsError):
            module.save_configuration(self.root,self.payload()['configuration'])
        resumed=module.save_configuration(self.root,self.payload()['configuration'],resumed=True)
        self.assertNotEqual(path,resumed)

    def test_resume_lineage_retains_prefix_without_replaying_training_events(self):
        payload=self.payload()
        payload.update(run_name='original_run',training_state={'episode_history':[
            {'episode':0,'traffic_scale':1.}, {'episode':1,'traffic_scale':.99}]})
        source=self.root/'source'/'latest.pt'
        module.save_checkpoint(source,payload)
        loaded=module.load_checkpoint(source)
        config=copy.deepcopy(loaded['configuration']);config['arguments'].update(save_dir='new',tb_logdir='new')
        target=module.save_resume_lineage(self.root/'new',source,loaded,config)
        lineage=json.loads(target.read_text(encoding='utf-8'))
        self.assertEqual(lineage['completed_prefix_count'],2)
        self.assertEqual(lineage['new_episode_start'],2)
        self.assertFalse(lineage['historical_events_reemitted'])
        self.assertEqual(lineage['source_checkpoint']['sha256'],loaded['_loaded_from']['sha256'])
        with self.assertRaises((ValueError, FileExistsError)):
            module.save_resume_lineage(source.parent,source,loaded,config)
        loaded['training_state']['episode_history'][1]['episode']=2
        with self.assertRaises(ValueError):
            module.save_resume_lineage(self.root/'bad',source,loaded,config)

    def test_resume_rejects_existing_output_or_TensorBoard_run_before_writing(self):
        payload=self.payload()
        payload.update(run_name='original_run',training_state={'episode_history':[
            {'episode':0}, {'episode':1}]})
        source=self.root/'source'/'latest.pt';module.save_checkpoint(source,payload)
        loaded=module.load_checkpoint(source)
        config=copy.deepcopy(loaded['configuration'])
        config['arguments']['tb_logdir']=str(self.root/'logs')
        (self.root/'logs/original_run').mkdir(parents=True)
        (self.root/'logs/original_run/events').write_text('old future events',encoding='utf-8')
        output=self.root/'new_run'
        with self.assertRaises(FileExistsError):
            module.save_resume_lineage(output,source,loaded,config)
        self.assertFalse(output.exists())
        self.assertEqual((self.root/'logs/original_run/events').read_text(),'old future events')
        config['arguments']['tb_logdir']=str(self.root/'new_logs')
        output.mkdir();(output/'old').write_text('preserve',encoding='utf-8')
        with self.assertRaises(FileExistsError):
            module.save_resume_lineage(output,source,loaded,config)
        self.assertEqual((output/'old').read_text(),'preserve')


if __name__=='__main__':
    unittest.main(verbosity=2)
