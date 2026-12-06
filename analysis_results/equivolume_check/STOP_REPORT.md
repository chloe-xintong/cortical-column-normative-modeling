# Stop at step 2: volume-model assertion failed

PLAN commit: `eb1e050`. No step 3–6 result was computed.

The columns use each subject's native FreeSurfer pial and white surfaces,
mapped to fsaverage vertices with saved native-triangle IDs and barycentric
weights. The areas for this check were the same subject's native `lh.area` and
`lh.area.pial`, interpolated with those saved weights. Source formula:
Wagstyl `surface_tools` `beta(alpha, aw, ap)` under the MIT license, copied
unchanged into `scripts/equivolume.py`. Its default area smoothing is 0 mm.

Test subject: D0007; 100 valid left-hemisphere ico4 analysis nodes selected
without replacement using NumPy seed 20261206. Equal-area limit matched
equidistant depths within 1e-10 via the removable-singularity wrapper;
all generated depth series were monotone with exact endpoints 0 and 1.
The independently specified truncated-cone volume-fraction test failed:
maximum absolute error across 100 nodes × 21 depths was **0.0443082414715657**,
versus required < 1e-6.

The source formula treats cross-sectional area as linear along the column;
the truncated-cone calculation treats radius as linear, making area quadratic.
Those models yield different depth locations for unequal pial and white areas.
The task requires both the original source formula and the truncated-cone
test, so this is a specification conflict rather than a numerical tolerance
issue. No geometry summary, MD resampling, agreement metric, age model, or
equivalence decision was produced.
