# Figure 6 modeling

## Preregistration and interim analysis

The A versus D interim result was exploratory and was viewed before the formal
R1 decision. R1 was committed in advance in `PREREGISTRATION.md`. Its
application is mechanical, using the complete Task 2 output from Slurm array
368976 and its dependent aggregation, and the interim result does not enter
that decision.

## Log-scale Task 4 run

The log-scale nested LOO may run before formal R1. Its full results remain
embargoed until R1 is determined. If R1 selects B, the run is invalid for
model selection and that disposition must be recorded here.

R1 selected D, and the log-scale run is eligible for R3 and R4. The
young-control LOO mean negative log predictive density was higher for B
than for A and D. The B-A confidence interval included zero. One possible
explanation is that the plug-in warped predictive distribution does not
propagate uncertainty in the fitted warp parameters, which may be substantial
with 37 participants. This mechanism was not tested.

Thickness remains in the main models based on Figure 3 and the prespecified
design constraint. The M00 and M01 thickness ablation is descriptive and
does not enter R3 or R4. In the ablated M01, bandwidth is independently
selected inside each outer training fold.

At Stop 2, the preregistered rules recommend M01. M01 improves MLL over M00
and its two-sided coverage is closer to the 95.45% target (R3). With
pooling selected, M11 is compared with M01 and does not meet the
noninferiority margin (R4). This recommendation is pending confirmation.

## Follow-up after R1

If D is confirmed, repeat the delta consistency analysis with log-scale
predictive T and compare with the existing linear-scale results. If B is
confirmed, use the shared age- and sex-stratified five-fold OOF design for
older controls and all available older controls per position for patient
scoring, as recorded in the preregistration amendment.

The older-control outer-depth tail calibration favors the log scale.
The final stage-two scale remains a Task 6 decision.
