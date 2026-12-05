"""Pure cached-array fixtures, no production data, learner or API."""
import unittest
import numpy as np

from experiments.semanticurban import check_rgb_reencoding as c


def fixture():
    base = np.zeros((4, 11), dtype=np.float32)
    base[:, :3] = [[255, 0, 128], [12, 80, 254], [0, 0, 0], [0, 255, 255]]
    parent = np.zeros((4, 29), dtype=np.float32)
    parent[:, 28] = [8, 10, 0, 22]
    raw_medians = np.asarray([[127.5, 51, 102], [11.5, 79.5, 201.5], [0, 0, 0], [13, 200, 251]], dtype=np.float64)
    valid = parent[:, 28] >= 8
    medians = np.zeros((4, 3), dtype=np.float32)
    deltas = np.zeros((4, 3), dtype=np.float32)
    medians[valid] = raw_medians[valid] / 255
    deltas[valid] = (base[valid, :3].astype(np.float64) - raw_medians[valid]) / 255
    parent[valid, 26] = np.linalg.norm(base[valid, :3].astype(np.float64) - raw_medians[valid], axis=1) / (255 * np.sqrt(3))
    return base, parent, np.column_stack((parent, medians)), np.column_stack((parent, deltas))


class RGBReencodingTests(unittest.TestCase):
    def test_real_valued_equivalence_and_rms_survive_float32_storage(self):
        result = c.check_arrays(*fixture())
        self.assertEqual(result["supported"], 3)
        self.assertEqual(result["unavailable"], 1)
        self.assertLessEqual(result["maximum_algebra_error_to_local_bound"], 1)
        self.assertLessEqual(result["maximum_rms_error_to_local_bound"], 1)

    def test_parent_change_is_rejected(self):
        base, parent, medians, signed = fixture()
        signed[0, 12] = 1
        with self.assertRaisesRegex(ValueError, "parent29"):
            c.check_arrays(base, parent, medians, signed)

    def test_nonzero_unavailable_or_wrong_signed_encoding_is_rejected(self):
        for row, column in ((2, 29), (0, 29)):
            base, parent, medians, signed = fixture()
            signed[row, column] += np.float32(.01)
            with self.subTest(row=row), self.assertRaises(ValueError):
                c.check_arrays(base, parent, medians, signed)

    def test_wrong_retained_contrast_is_rejected(self):
        base, parent, medians, signed = fixture()
        parent[0, 26] += np.float32(.01)
        medians[:, :29] = parent
        signed[:, :29] = parent
        with self.assertRaisesRegex(ValueError, "RMS"):
            c.check_arrays(base, parent, medians, signed)

    def test_support_gate_and_column_widths_are_checked(self):
        base, parent, medians, signed = fixture()
        parent[0, 28] = 4
        medians[:, :29] = parent
        signed[:, :29] = parent
        with self.assertRaisesRegex(ValueError, "availability"):
            c.check_arrays(base, parent, medians, signed)
        with self.assertRaises(ValueError):
            c.check_arrays(base, parent, medians[:, :-1], signed)


if __name__ == "__main__":
    unittest.main()
