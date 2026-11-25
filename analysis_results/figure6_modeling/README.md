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

## Follow-up after R1

If D is confirmed, repeat the delta consistency analysis with log-scale
predictive T and compare with the existing linear-scale results. If B is
confirmed, validate the hybrid LOO on 50 randomly selected nodes stratified
by hemisphere with a fixed seed. Require exact agreement in the
`abs(z) > 2` classification before using the hybrid in a full run.
