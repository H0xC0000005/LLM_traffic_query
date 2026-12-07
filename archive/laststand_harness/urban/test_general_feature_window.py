"""One-window yield and saved-window resume, with no real extraction/training."""
from pathlib import Path
import tempfile,json,sys,unittest
from unittest.mock import patch
import general_feature_window as window


class GeneralWindowResumeTests(unittest.TestCase):
    def test_each_invocation_prepares_one_window_and_reuses_completed_window(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);here=root/'urban';here.mkdir();study=root/'study';study.mkdir()
            plan_path=root/'plan.json';plan_path.write_text('{}')
            source=root/'source.py';source.write_text('pass\n')
            mapping=root/'mapping.yaml';mapping.write_text('[]\n')
            key='ordinary_draw03';arm={'source_record':window.e.pin(source),'mapping_record':window.e.pin(mapping),'feature_id':'fixed'}
            item={'candidate_id':key,'plan':window.e.pin(plan_path),'arm':key+'_corrected'}
            plan={'stop_file':str(study/'STOP_REQUESTED')}
            frozen={'primary_order':[key],'candidates':[item],'guard_limits':{'startup_available_gib':32}}
            (here/'CANDIDATE_EXECUTION_PLAN.json').write_text(json.dumps(frozen))
            starts=[]
            def guarded(spec):
                starts.append(spec)
                output=Path(spec['output_root']);output.mkdir(parents=True)
                (output/'guard.json').write_text(json.dumps({'status':'completed','spec':spec}))
                return 0
            with patch.multiple(window,ROOT=root,HERE=here,STUDY=study), \
                 patch.object(sys,'argv',['general_feature_window.py','--key',key]), \
                 patch.object(window.e,'load_plan',return_value=plan), \
                 patch.object(window.e,'arm_named',return_value=arm), \
                 patch.object(window,'resources',return_value={'available_gib':64}), \
                 patch.object(window,'resolve_spec',side_effect=lambda raw:raw), \
                 patch.object(window,'run',side_effect=guarded), \
                 patch.object(window.e,'fit_arm',side_effect=AssertionError('Feature-only worker must not train')):
                self.assertEqual(window.main(),0)
                self.assertEqual(len(starts),1)
                self.assertEqual(starts[0]['argv'][starts[0]['argv'].index('--start')+1],'0')
                first=(Path(starts[0]['output_root'])/'guard.json').read_bytes()
                self.assertEqual(window.main(),0)
                self.assertEqual(len(starts),2)
                self.assertEqual(starts[1]['argv'][starts[1]['argv'].index('--start')+1],'5')
                self.assertEqual((Path(starts[0]['output_root'])/'guard.json').read_bytes(),first)
                self.assertFalse((here/'PROGRAM_PREPARATION_CLAIMS'/f'{key}.lock').exists())


if __name__=='__main__':unittest.main()
