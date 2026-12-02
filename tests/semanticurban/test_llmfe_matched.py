"""Full reference-block identity, explicit row gathering and metric conventions."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import scipy

ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from experiments.semanticurban.llmfe_matched import canonical,gather_rows,metrics,raw_hash,verified_cache


def cache_fixture(root):
    ids=np.array([1,4,8,11],dtype='<i8'); matrix=np.arange(8,dtype=np.float32).reshape(4,2)
    columns=['a','b']; impl={'source_sha256':'pinned'}
    meta={'schema':'semanticurban.scene-features.v1','scene':'scene','block':'generated','columns':columns,
          'columns_sha256':sha256(canonical(columns).encode()).hexdigest(),'implementation':impl,
          'environment':{'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__},
          'row_ids_sha256':raw_hash(ids),'sample_manifest_sha256':'approved','observation_arrays':{}}
    text=canonical(meta); path=root/f"generated-{sha256(text.encode()).hexdigest()}.npz"
    np.savez(path,metadata=text,point_indices=ids,matrix=matrix,matrix_sha256=raw_hash(matrix))
    args={'scene_id':'scene','full_ids':ids,'columns':columns,'block':'generated','implementation':impl,'allowed_manifests':{'approved'}}
    return path,args,matrix,text


class MatchedDiagnostic(unittest.TestCase):
    def test_full_identity_is_checked_before_explicit_gather(self):
        with tempfile.TemporaryDirectory() as scratch:
            path,args,matrix,text=cache_fixture(Path(scratch))
            full,meta,receipt=verified_cache(path,**args)
            selected,positions=gather_rows(args['full_ids'],full,np.array([11,4]))
            np.testing.assert_array_equal(selected,matrix[[3,1]])
            self.assertEqual(positions.tolist(),[3,1])
            self.assertEqual(receipt['full_rows'],4)
            damaged=matrix.copy(); damaged[0,0]+=1 # Even an UNSELECTED row must be verified.
            np.savez(path,metadata=text,point_indices=args['full_ids'],matrix=damaged,matrix_sha256=raw_hash(matrix))
            with self.assertRaisesRegex(ValueError,'digest'):
                verified_cache(path,**args)

    def test_wrong_program_manifest_and_row_order_are_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            path,args,matrix,text=cache_fixture(Path(scratch))
            with self.assertRaisesRegex(ValueError,'metadata'):
                verified_cache(path,**{**args,'implementation':{'source_sha256':'other'}})
            with self.assertRaisesRegex(ValueError,'unapproved'):
                verified_cache(path,**{**args,'allowed_manifests':{'other'}})
            with self.assertRaisesRegex(ValueError,'metadata'):
                verified_cache(path,**{**args,'full_ids':args['full_ids'][::-1]})

    def test_gather_rejects_missing_or_duplicate_query_ids(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            gather_rows([1,4],np.zeros((2,1)),[2])
        with self.assertRaisesRegex(ValueError,'outside'):
            gather_rows([1,4],np.zeros((2,1)),[4,4])

    def test_absent_zero_and_supported_macro_are_explicit(self):
        result=metrics(np.array([1,1,2,2]),np.array([1,2,2,2]))
        self.assertEqual(result['positive_gt_class_ids'],[1,2])
        self.assertAlmostEqual(result['miou23_absent_zero'],(1/2+2/3)/23)
        self.assertAlmostEqual(result['miou_positive_gt_classes'],(1/2+2/3)/2)


if __name__=='__main__': unittest.main()
