"""Claims exclude concurrent publishers, survive waits, and release on failure."""
from pathlib import Path
import tempfile,threading,time,unittest,json
from source_preparation_claim import source_claim


class ClaimTests(unittest.TestCase):
    def test_competing_owner_waits_for_release(self):
        with tempfile.TemporaryDirectory() as temp:
            acquired=threading.Event();events=[]
            def other():
                with source_claim(temp,'same','other'):
                    events.append('other');acquired.set()
            with source_claim(temp,'same','first'):
                thread=threading.Thread(target=other);thread.start()
                self.assertFalse(acquired.wait(0.05))
                self.assertEqual(json.loads((Path(temp)/'same.lock').read_text())['owner'],'first')
            self.assertTrue(acquired.wait(3));thread.join()
            self.assertEqual(events,['other']);self.assertFalse((Path(temp)/'same.lock').exists())

    def test_waiting_stop_never_removes_other_owners_claim(self):
        with tempfile.TemporaryDirectory() as temp:
            with source_claim(temp,'same','first'):
                old=(Path(temp)/'same.lock').read_bytes()
                with source_claim(temp,'same','second',stop=lambda:True) as claim:self.assertIsNone(claim)
                self.assertEqual((Path(temp)/'same.lock').read_bytes(),old)

    def test_exception_releases_only_transient_claim_preserving_results(self):
        with tempfile.TemporaryDirectory() as temp:
            result=Path(temp)/'completed_page.npz';result.write_bytes(b'preserved')
            with self.assertRaisesRegex(RuntimeError,'failure'):
                with source_claim(temp,'same','first'):raise RuntimeError('failure')
            self.assertFalse((Path(temp)/'same.lock').exists())
            self.assertEqual(result.read_bytes(),b'preserved')

    def test_different_programs_can_prepare_concurrently(self):
        with tempfile.TemporaryDirectory() as temp:
            with source_claim(temp,'first','lane1'),source_claim(temp,'second','general'):
                self.assertTrue((Path(temp)/'first.lock').exists());self.assertTrue((Path(temp)/'second.lock').exists())


if __name__=='__main__':unittest.main()
