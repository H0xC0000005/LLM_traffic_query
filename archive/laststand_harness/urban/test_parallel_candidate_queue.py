"""Scientific barriers, bounded slots and conservative crash/claim recovery."""
from pathlib import Path
import tempfile,json,os,unittest
from unittest.mock import patch
import parallel_candidate_queue as queue


class ClaimRecoveryTests(unittest.TestCase):
    def test_duplicate_claim_cannot_start_another_model(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.lock';first=queue.token_claim(path,'source-seed155')
            with self.assertRaises(FileExistsError):queue.token_claim(path,'source-seed155')
            self.assertEqual(queue.read(path)['token'],first['token'])
            queue.release_claim(path,first['token'])

    def test_never_reclaims_live_or_unobserved_owner(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.lock';claim=queue.token_claim(path,'source-seed155')
            for observed,pid in ((False,os.getpid()),(True,os.getpid()+100000)):
                with self.assertRaises(RuntimeError):queue.reclaim_after_observed_exit(path,claim['token'],[],observed,pid)
                self.assertTrue(path.exists())
            queue.release_claim(path,claim['token'])

    def test_stale_running_or_failed_guard_never_proves_owner_dead(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.lock';claim=queue.token_claim(path,'source-seed155');guard=Path(temp)/'guard.json'
            for status in ('starting','running','failed','guarded'):
                guard.write_text(json.dumps({'status':status,'observed_utc':'2000-01-01T00:00:00+00:00'}))
                with self.assertRaisesRegex(RuntimeError,'cannot be automatically reclaimed'):
                    queue.reclaim_after_observed_exit(path,claim['token'],[guard],True,os.getpid())
                self.assertTrue(path.exists())
            queue.release_claim(path,claim['token'])

    def test_observed_crash_after_durable_fit_can_resume_score_without_refit(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.lock';claim=queue.token_claim(path,'source-seed155')
            guard=Path(temp)/'fit_guard.json';guard.write_text(json.dumps({'status':'completed','breach':None}))
            model=Path(temp)/'forest.joblib';model.write_bytes(b'existing-durable-model')
            proof=queue.reclaim_after_observed_exit(path,claim['token'],[guard,Path(temp)/'score_guard.json'],True,os.getpid())
            self.assertEqual(proof['repeated_RF_fits'],0);self.assertFalse(path.exists())
            self.assertEqual(model.read_bytes(),b'existing-durable-model')

    def test_observed_crash_before_any_guard_started_is_reclaimable(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'model.lock';claim=queue.token_claim(path,'source-seed155')
            queue.reclaim_after_observed_exit(path,claim['token'],[],True,os.getpid())
            self.assertFalse(path.exists())

    def test_duplicate_model_worker_does_not_execute_or_remove_other_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);claims=root/'claims';claims.mkdir()
            key='ordinary_draw01';sealed=root/'sealed.json'
            sealed.write_text(json.dumps({'candidates':[{'candidate_id':key}],'seeds':[155,156,157,158]}))
            helper=root/'helper.py';helper.write_text('pass\n')
            parallel=root/'parallel.json';parallel.write_text(json.dumps({'execution_plan':queue.e.pin(sealed),'serial_helper':queue.e.pin(helper)}))
            task=root/'task.json';status=root/'status.json';task.write_text(json.dumps({'candidate_id':key,'seed':155,'status':str(status)}))
            lock=claims/(key+'-seed155.lock');original=queue.token_claim(lock,'other-live-worker')
            with patch.multiple(queue,PLAN=parallel,CLAIMS=claims),patch.object(queue.serial,'execute',side_effect=AssertionError('Duplicate model was executed')):
                self.assertEqual(queue.model_worker(task),87)
            self.assertEqual(queue.read(lock)['token'],original['token'])
            self.assertEqual(queue.read(status)['status'],'blocked_duplicate_claim')
            queue.release_claim(lock,original['token'])

    def test_existing_completed_fit_guard_resumes_only_score_after_supervisor_failure(self):
        serial=queue.serial
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);execution=root/'execution';execution.mkdir();plan=root/'plan.json';plan.write_text('{}')
            item={'candidate_id':'ordinary_draw01','plan':queue.e.pin(plan),'arm':'ordinary_draw01_corrected'}
            state={'limits':{'startup_available_gib':32}}
            stages=[];saved=False
            def guarded(spec):
                nonlocal saved
                stage=spec['argv'][spec['argv'].index('--stage')+1];stages.append(stage)
                output=Path(spec['output_root']);output.mkdir(parents=True)
                (output/'guard.json').write_text(json.dumps({'status':'completed','spec':spec}))
                if stage=='fit':raise RuntimeError('simulated supervisor failure after durable fit')
                saved=True;return 0
            with patch.multiple(serial,ROOT=root,EXECUTION=execution,STATE=root/'state.json'), \
                 patch.object(serial,'readiness',return_value={'proof':'same-inputs'}), \
                 patch.object(serial,'stopped',return_value=False), \
                 patch.object(serial,'resources',return_value={'available_gib':64}), \
                 patch.object(serial,'resolve_spec',side_effect=lambda raw:raw), \
                 patch.object(serial,'run',side_effect=guarded), \
                 patch.object(serial,'completed_score',side_effect=lambda *args:{'candidate_id':item['candidate_id'],'seed':155,'miou23':0.2} if saved else None):
                with self.assertRaisesRegex(RuntimeError,'simulated supervisor'):
                    serial.execute(item,155,state)
                self.assertTrue(serial.execute(item,155,state))
            self.assertEqual(stages,['fit','score'],'The durable fit must not run twice.')


class FullParallelScheduleTests(unittest.TestCase):
    def fixture(self):
        keys=[f'{variant}_draw{draw:02d}' for draw in (1,2,3)
              for variant in ('ordinary','contrast','semantic_cases','outcome_cases')]
        paths=[];primary=[]
        for draw in (1,2,3):
            suffix=f'_draw{draw:02d}'
            judge=['ordinary'+suffix,'semantic_cases'+suffix] if draw<3 else ['outcome_cases'+suffix,'semantic_cases'+suffix]
            uniform=['contrast'+suffix,'ordinary'+suffix] if draw<3 else ['ordinary'+suffix,'outcome_cases'+suffix]
            paths.append({'draw':draw,'judge_pair':judge,'uniform_pair':uniform})
            primary.extend(dict.fromkeys(judge+uniform))
        sealed={'primary_order':primary,'candidates':[{'candidate_id':key} for key in keys],'seeds':[155,156,157,158],'guard_limits':{'startup_available_gib':32}}
        return sealed,{'paths':paths},set(keys)

    def test_three_slots_execute_exactly48_unique_jobs_with_all_barriers(self):
        sealed,schedule,ready=self.fixture();outcomes={};active=[];trace=[];max_active=0
        while True:
            phase,tasks,winners=queue.phase_tasks(sealed,schedule,outcomes,ready)
            if phase=='completed':break
            for task in tasks:
                if task in active:continue
                if len(active)==3:break
                active.append(task);trace.append((phase,task));max_active=max(max_active,len(active))
            self.assertTrue(active)
            # Finish in reverse order to stress asynchronous phase boundaries.
            key,seed=active.pop()
            value={'ordinary':0.4,'contrast':0.1,'semantic_cases':0.3,'outcome_cases':0.2}[key.rsplit('_draw',1)[0]]
            outcomes[(key,seed)]={'candidate_id':key,'seed':seed,'miou23':value}
        self.assertEqual(len(trace),48);self.assertEqual(len({task for _,task in trace}),48);self.assertEqual(max_active,3)
        self.assertEqual({task for phase,task in trace[:9]},{(key,155) for key in sealed['primary_order']})
        phases=[phase for phase,_ in trace]
        first_audit=phases.index('remaining_all_bank_audit')
        self.assertTrue(all(phase=='selected_confirmations156-158' for phase in phases[9:first_audit]))
        self.assertTrue(all(phase=='remaining_all_bank_audit' for phase in phases[first_audit:]))
        self.assertEqual(queue.phase_tasks(sealed,schedule,outcomes,ready)[0],'completed')
        self.assertEqual(queue.phase_tasks(sealed,schedule,outcomes,ready)[1],[])

    def test_no_confirmation_or_outside_audit_bypasses_missing_primary(self):
        sealed,schedule,ready=self.fixture();ready.remove(sealed['primary_order'][-1])
        outcomes={(key,155):{'miou23':0.2} for key in sealed['primary_order'][:-1]}
        phase,tasks,winners=queue.phase_tasks(sealed,schedule,outcomes,ready)
        self.assertEqual(phase,'primary155');self.assertEqual(tasks,[]);self.assertIsNone(winners)

    def test_actual_coordinator_dispatches48_with_three_mock_workers_then_resumes_without_jobs(self):
        sealed,schedule,ready=self.fixture()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory=root/'parallel';directory.mkdir();execution=root/'execution';execution.mkdir()
            sealed_path=root/'sealed.json';sealed_path.write_text('{}')
            schedule_path=root/'schedule.json';schedule_path.write_text(json.dumps(schedule));sealed['schedule']=queue.e.pin(schedule_path)
            helper=root/'helper.py';helper.write_text('pass\n')
            plan_path=directory/'PLAN.json';plan_path.write_text(json.dumps({'source':queue.e.pin(Path(queue.__file__)),
                'serial_helper':queue.e.pin(helper),'execution_plan':queue.e.pin(sealed_path)}))
            lease=directory/'lease.json';lease.write_text(json.dumps({'maximum_general_workers':3}))
            old=root/'old.json';old.write_text(json.dumps({'status':'stopped_or_yielded'}))
            activation=directory/'activation.json';activation.write_text(json.dumps({'old_supervisor_state':queue.e.pin(old),'all_old_guarded_work_terminal':True}))
            outcomes={};launched=[];living=set();peak=0
            class FakeProcess:
                def __init__(self,argv,**kwargs):
                    nonlocal peak
                    self.task=queue.read(argv[-1]);self.pid=10000+len(launched);self.ticks=0;self.done=False
                    launched.append((self.task['candidate_id'],self.task['seed']))
                    living.add(self.pid);peak=max(peak,len(living))
                def poll(self):
                    self.ticks+=1
                    if self.ticks<7:return None
                    if not self.done:
                        key=self.task['candidate_id'];seed=self.task['seed']
                        value={'ordinary':0.4,'contrast':0.1,'semantic_cases':0.3,'outcome_cases':0.2}[key.rsplit('_draw',1)[0]]
                        path=root/f'{key}-{seed}.json';path.write_text(json.dumps({'miou23':value}))
                        outcomes[(key,seed)]={'candidate_id':key,'seed':seed,'miou23':value,'score':queue.e.pin(path)}
                        living.remove(self.pid);self.done=True
                    return 0
            with patch.multiple(queue,ROOT=root,DIRECTORY=directory,CLAIMS=directory/'claims',PLAN=plan_path,LEASE=lease,ACTIVATION=activation), \
                 patch.multiple(queue.serial,STATE=root/'STATUS.json',SEALED=sealed_path,EXECUTION=execution), \
                 patch.object(queue.serial,'load_frozen',return_value=sealed), \
                 patch.object(queue.serial,'readiness',return_value={'same-inputs':True}), \
                 patch.object(queue.serial,'stopped',return_value=False), \
                 patch.object(queue,'outcomes_for',side_effect=lambda _:dict(outcomes)), \
                 patch.object(queue.subprocess,'Popen',side_effect=FakeProcess), \
                 patch.object(queue.time,'sleep',return_value=None):
                self.assertEqual(queue.coordinator(),0)
                original=launched.copy();self.assertEqual(queue.coordinator(),0)
                self.assertEqual(launched,original)
            self.assertEqual(len(launched),48);self.assertEqual(len(set(launched)),48);self.assertEqual(peak,3)
            self.assertEqual(set(launched[:9]),{(key,155) for key in sealed['primary_order']})
            self.assertEqual(queue.read(execution/'COMPLETION.json')['pending_count'],0)
            self.assertFalse((directory/'COORDINATOR.lock').exists())


if __name__=='__main__':unittest.main()
