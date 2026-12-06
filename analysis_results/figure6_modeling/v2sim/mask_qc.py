"""QC overlays of the DWI b0 brain mask (BET -f 0.30) and the V2 tissue support W for participants in the
amendment-c exclusion set. Sagittal and coronal slices through the mask centre of mass; mean b0 in gray,
b0 mask outline in red, W (resampled FAST support, S >= 0.5) outline in cyan. Output: outputs/v2_simulation/mask_qc/."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import center_of_mass

from common import OUT, PVE, cohort, dwi_to_t1_voxel_matrix, resample_pve

IDS = ['D0360', 'D0113', 'D0236', 'D0417', 'D0228', 'D0100']


def main():
    c = cohort().set_index('subject_id')
    for sid in IDS:
        row = c.loc[sid]
        d = Path(row.md_image).parent
        b0 = np.asarray(nib.load(str(d / f'{sid}_corrected_mean_b0.nii.gz')).dataobj, float)
        mask = np.asarray(nib.load(str(d / f'{sid}_corrected_mean_b0_brain_mask.nii.gz')).dataobj) > 0
        m, shape = dwi_to_t1_voxel_matrix(Path(row.t1_nu), Path(row.transform_path), Path(row.md_image))
        s = sum(resample_pve(PVE / sid / f'{sid}_pve_{k}.nii.gz', m, shape) for k in range(3))
        w = s >= .5
        ci = [int(round(x)) for x in center_of_mass(mask)]
        vmax = np.percentile(b0[mask], 99)
        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        for a, (sl, title) in zip(ax, [(np.s_[ci[0], :, :], f'sagittal x={ci[0]}'), (np.s_[:, ci[1], :], f'coronal y={ci[1]}')]):
            a.imshow(b0[sl].T, origin='lower', cmap='gray', vmin=0, vmax=vmax)
            a.contour(mask[sl].T, [.5], colors='red', linewidths=.8)
            a.contour(w[sl].T, [.5], colors='cyan', linewidths=.6)
            a.set_title(title); a.axis('off')
        fig.suptitle(f'{sid}: b0 mask (red) {int(mask.sum()):,} vox; W (cyan) {int(w.sum()):,} vox; mask outside W {int((mask & ~w).sum()):,}')
        fig.tight_layout()
        fig.savefig(OUT / 'mask_qc' / f'{sid}_b0_mask_overlay.png', dpi=110)
        plt.close(fig)
        print(sid, flush=True)


if __name__ == '__main__':
    main()
