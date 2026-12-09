# STOP at coordinate reconstruction validation (step 2)

The prespecified plan was committed as `7970ce8` before new computation.
The frozen 20-person sample is `subjects_20.csv` (5 young CN and 15 older CN,
seed 20261206). No step 3–6 geometry result or R6 age-prediction comparison
was computed.

The actual O2-FS MD workflow is `mri_vol2surf --trgsubject fsaverage`, which
maps to the template inside that command. The separate `mri_surf2surf` command
in the Figure 5 code maps column length, not MD. The local execution host has
GLIBC 2.28 and cannot run the existing FreeSurfer binary, so the native
`mri_vol2surf` validation jobs were run on Slurm job `378151`. They generated
2 subjects × 2 hemispheres × 21 depths under `native_validation/`.

Reconstruction used the documented white-vertex position, cortical thickness,
and normalized mean adjacent-face normal, with the existing register.dat and
tkRAS-to-DWI transform helpers. At each depth, it compared trilinearly sampled
MD against the native-surface mri_vol2surf output before fsaverage mapping.
Results are in `native_coordinate_validation_by_depth.csv` and
`vol2surf_coordinate_validation.json`.

**Required maximum relative difference <1e-4 failed.** The overall maximum
was **0.1397652288064039** at D0086, left hemisphere, depth index 14. The
median relative differences across individual depth/hemisphere comparisons
were around 4e-7 to 1e-6, but the prespecified maximum criterion is not met.
At white endpoint depth index 20, three of the four subject-hemisphere maxima
also exceeded 1e-4. The source of the outliers is not established; no
normal, transform or interpolation convention was changed after this result.
Further geometry, blur, noise, and age-prediction computations are stopped.
