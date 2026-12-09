# N2 exploratory split-half check of A8 negative PC2 nodes

Seed `20261206` assigns the 193 CN to two disjoint groups, balancing within young/older status and age decade. Group 0 has 97 people (19 young, 78 older); group 1 has 96 (18 young, 78 older). Each group separately estimates the young-reference PCA basis, aligns it to the frozen full-sample orientation, and fits the existing A8 Z2 model. The output is the 55-to-75-year PC2 change in young-reference SD units per node.

The target set is the 27 nodes whose **full-sample** A8 PC2 percentile 95% CI is wholly below zero. In each split, all 27 target nodes have a negative point estimate. The median target-node estimates are −0.267 and −0.289. Across all 4,687 nodes, 194 have a negative estimate in both splits; the between-split spatial correlation is 0.392 on finite nodes. One node is nonfinite in group 0 and lies outside the target set.

This is a descriptive sign-repeatability check. The 27 nodes were selected using the full sample, so the two split estimates are not independent validation of that selection. No split-specific CIs or corrected node-level significance claims are made.

Files: `split_membership.csv`, `node_split_half.csv`, `summary.json`, and `run_split_half.py`.
