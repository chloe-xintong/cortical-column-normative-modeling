# Task 4 log-scale nested LOO

Corrected implementation: covariates centred per node, pooled intercept = kernel mean of local means, unpooled intercept = local mean, log-variance digamma correction. Grid and rules unchanged from the original run in task4_log. M01u: nested choice restricted to unpooled-intercept options (R6 sensitivity). M01nc/M11nc: chosen bandwidth without the variance correction.

The four Figure 3 basis vectors were fixed before fitting. Bandwidth and intercept smoothing are selected independently for M01 and M11 by inner LOO with matched support. The bandwidth curve is descriptive and nonnested.
