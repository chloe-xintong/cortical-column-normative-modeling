"""Known-zero/mixed-stencil checks that retain pre-cleaning failures."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import nibabel as nib
import numpy as np
import pandas as pd

from run_subject import boundary_audit


class BoundaryAuditTests(unittest.TestCase):
    def test_outer_pial_zero_and_mixed_stencil_survive_cleaning(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);volume=np.zeros((5,5,5),dtype=np.float32);volume[2:]=1.
            for name in ['md','mask']:
                nib.save(nib.Nifti1Image(volume,np.eye(4)),root/f'{name}.nii.gz')
            coords=np.zeros((2,21,3));coords[:]=[1.5,2,2];coords[1,:,0]=1.
            raw=np.full((2,21),.5);raw[1]=0.
            fields={'dwi_voxel_coordinates':coords,'profiles':raw,'in_analysis_mask':np.ones(2,bool),
                    'mapping_valid':np.ones(2,bool),'depth_fractions':np.linspace(0,1,21),
                    'depth_direction':np.array('pial_to_white'),
                    'coordinate_indexing':np.array('0-based after subtracting 1 from transform output')}
            np.savez(root/'raw.npz',**fields)
            clean=raw.copy();clean[1]=np.nan
            np.savez(root/'clean.npz',profiles=clean,column_valid=np.array([True,False]))
            row=SimpleNamespace(subject_id='synthetic',md_image=str(root/'md.nii.gz'),
                                dwi_brain_mask=str(root/'mask.nii.gz'),
                                profile_lh=str(root/'raw.npz'),profile_rh=str(root/'raw.npz'),
                                clean_profile_lh=str(root/'clean.npz'),clean_profile_rh=str(root/'clean.npz'))
            result=boundary_audit(row,root)
            self.assertEqual(result['status'],'complete')
            d=pd.read_csv(root/'depth_md_mask_audit.csv')
            outer=d[d.depth_index.eq(0)].iloc[0]
            self.assertTrue(outer.outer_0_20pct)
            self.assertEqual(outer.raw_n_zero,1)
            self.assertEqual(outer.clean_n_nonfinite,1)
            self.assertEqual(outer.retained_raw_n_zero,0)
            self.assertEqual(outer.n_mixed_mask_interpolation_stencil,1)
            self.assertEqual(outer.n_interpolation_not_fully_in_mask,2)
            self.assertLess(outer.raw_vs_replayed_md_max_abs_error,1e-10)
            self.assertEqual(d[d.depth_index.eq(20)].outer_0_20pct.sum(),0)


if __name__=='__main__':
    unittest.main()
