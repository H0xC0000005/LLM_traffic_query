"""Verify the two bounded lanes cannot expand learner work or collide."""
from pathlib import Path
import importlib.util
import unittest
from unittest.mock import patch
import tempfile,json
from datetime import datetime,timezone

spec=importlib.util.spec_from_file_location('canonical_feature_queue',Path(__file__).with_name('canonical_feature_queue.py'))
queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)


class ResourceLaneTests(unittest.TestCase):
    def test_lane_two_needs_low_cpu_and_existing_rss(self):
        resources={'available_gib':33,'free_disk_gib':100,'host_cpu_percent':25}
        existing=[{'candidate_id':'other','resources':{'tree_rss_gib':0.7}}]
        self.assertTrue(queue.permitted(2,'this',resources,existing))
        self.assertFalse(queue.permitted(2,'this',{**resources,'host_cpu_percent':61},existing))
        existing[0]['resources']['tree_rss_gib']=1.1
        self.assertFalse(queue.permitted(2,'this',resources,existing))

    def test_same_program_pages_never_publish_concurrently(self):
        with self.assertRaisesRegex(ValueError,'same program'):
            queue.permitted(2,'same',{'available_gib':33,'free_disk_gib':100,'host_cpu_percent':25},
                            [{'candidate_id':'same','resources':{'tree_rss_gib':0.1}}])

    def test_startup_and_disk_floors_apply_both_lanes(self):
        for lane in (1,2):
            self.assertFalse(queue.permitted(lane,'x',{'available_gib':31,'free_disk_gib':100,'host_cpu_percent':0},[]))
            self.assertFalse(queue.permitted(lane,'x',{'available_gib':33,'free_disk_gib':19,'host_cpu_percent':0},[]))

    def test_fresh_guard_progress_avoids_cross_process_psutil(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);guard=root/'guard.json';progress=root/'progress.json'
            guard.write_text(json.dumps({'status':'running','pid':12345}))
            progress.write_text(json.dumps({'observed_utc':datetime.now(timezone.utc).isoformat(),'tree_rss_gib':0.4}))
            (root/'LANE_1_STATUS.json').write_text(json.dumps({'active_guard':str(guard),'candidate_id':'a'}))
            with patch.object(queue,'DIRECTORY',root),patch.object(queue.psutil,'Process',side_effect=AssertionError('Cross-context inspection forbidden')):
                lanes=queue.active_lanes()
            self.assertEqual(lanes[0]['resources']['tree_rss_gib'],0.4)

    def test_missing_or_stale_observer_fails_closed_for_second_lane(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);guard=root/'guard.json';progress=root/'progress.json'
            guard.write_text(json.dumps({'status':'running','pid':12345}))
            (root/'LANE_1_STATUS.json').write_text(json.dumps({'active_guard':str(guard),'candidate_id':'a'}))
            for timestamp in (None,'2000-01-01T00:00:00+00:00'):
                if timestamp:progress.write_text(json.dumps({'observed_utc':timestamp,'tree_rss_gib':0.4}))
                with patch.object(queue,'DIRECTORY',root):lanes=queue.active_lanes()
                self.assertFalse(queue.permitted(2,'b',{'available_gib':33,'free_disk_gib':100,'host_cpu_percent':20},lanes))

    def test_completed_guard_does_not_reserve_an_idle_lane(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);guard=root/'guard.json'
            guard.write_text(json.dumps({'status':'completed','pid':12345}))
            (root/'LANE_1_STATUS.json').write_text(json.dumps({'active_guard':str(guard),'candidate_id':'a'}))
            with patch.object(queue,'DIRECTORY',root):self.assertEqual(queue.active_lanes(),[])


if __name__=='__main__':unittest.main()
