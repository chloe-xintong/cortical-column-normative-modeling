# A8 bootstrap numerical amendment (2026-12-05)

The preregistered A8 run produced 1,702 of 2,000 draw files. The remaining
draws stopped at the existing finite-value assertion because resampling 37
young participants with replacement can leave only one distinct valid young
observation at a node. For example, draw 1 has three undefined PC SD cells at
one node. No 2,000-draw A8 interval or regional inference has been produced.

For a node/PC cell whose resampled young-score SD is nonfinite or zero, use the
SD of all 37 original young scores projected onto that draw's aligned basis.
This fallback is applied only to undefined cells; all other cells continue to
use the resampled young-score SD. Record the number of fallback cells per draw.
It preserves the fixed draw seeds, young/older stratification, basis refitting,
Z2 refitting and 2,000-draw target. The fallback makes the affected cells
conditional on the original young sample; their count must be reported with
the final inference. This amendment was made after inspecting failure logs and
the 1,702 successfully written draw files, so it is a post-failure numerical
repair and must not be described as preregistered.

## Second numerical repair after the first rerun

The first repair recovered 255 additional files, leaving 43 missing. Inspection
of draws 13 and 20 showed a finite young SD but a nonfinite Z2 predicted mean
at node 3537, where the bootstrap sample lacked enough distinct valid data
for that node's fit. For any node/PC cell with nonfinite model delta after the
registered refit, substitute the original full-CN A8 point delta in T-equivalent
units for that cell. Do not substitute any other cell. Count and report all
substituted cells and draws. This keeps 2,000 fixed-seed draws and the original
fits everywhere they are defined. It conditions the rare undefined cells on
the full sample and may narrow their intervals. This repair was specified
after reviewing the first rerun failures and is not preregistered.
