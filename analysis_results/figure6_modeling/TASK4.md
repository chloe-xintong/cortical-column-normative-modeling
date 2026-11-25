# Task 4 infrastructure

`task4.py` supports raw-MD Gaussian and log-MD Gaussian regression.
`python -m analysis_results.figure6_modeling.task4 --mode smoke` verifies the code on
four nearby ico4 nodes and all 21 depths. The entry point has no full-run mode.

The graph uses the frozen ico4 edge list and the corresponding vertex
coordinates on each hemisphere's fsaverage4 white surface. Edge lengths
are Euclidean millimetres. Dijkstra operates on the induced valid-node
graph, and each kernel row contains only neighbors within three bandwidths.
The kernel is built in bounded source blocks and stored as a sparse matrix.

Local OLS fits precede smoothing. Slopes are averaged with Gaussian kernel
weights times inverse squared standard errors. Intercepts stay local by
default and can optionally use the same bandwidth as slopes. Residual
variances are averaged on the log scale with precision equal to the inverse
trigamma of half the residual degrees of freedom. The same rule applies to
nonzero remainder variances. This uses coefficient-level precision weighting,
with separate pooling of each coefficient and preservation of unfit
locations. Zero bandwidth directly returns the unpooled fit.

PCA fitting uses complete profiles and an externally supplied orthonormal
basis. The projected scores use the same covariates as the depth fits.
Reconstruction includes a zero-mean remainder with depthwise residual
variance estimated after regressing the omitted profile on the local
design. The predictive scale squared applies the local leverage correction
to the sum of the projected variances and the remainder variance. The
Student t marginal uses local residual degrees of freedom, so t densities
for pooled fits are working approximations. The log-scale density includes
the original-MD Jacobian. Column deviation uses the requested diagonal
component D² and chi-square reference. Full-basis mean equivalence assumes
the depth fits use the same training rows as the PCA fit. With incomplete
profiles, positionwise and complete-profile fits can have different rows.
