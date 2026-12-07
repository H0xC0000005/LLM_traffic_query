"""Nonprimary feature work never bypasses an available primary source."""
import unittest
from early_audit_lane1 import no_unclaimed_primary


class PrimaryPriorityTests(unittest.TestCase):
    def test_unclaimed_primary_blocks_audit_admission(self):
        self.assertFalse(no_unclaimed_primary(['s3','c1'],['s3'],[]))

    def test_owned_remaining_primaries_allow_idle_lane_work(self):
        self.assertTrue(no_unclaimed_primary(['s3','c1'],['s3'],['c1']))

    def test_completed_primary_bank_allows_audit_preparation(self):
        self.assertTrue(no_unclaimed_primary([],[],[]))


if __name__=='__main__':unittest.main()
