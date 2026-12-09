# A10 Steps 3–4 and post-hoc sensitivity report

Computed after the frozen plan and the separately committed post-hoc Amendment 2. The A10 claims are spatial correspondence only. PC2 and PC3 age changes are reference outcomes sensitive to partial volume.

## Frozen main analysis

`baseline_results.csv` contains 24 baseline spin tests and `aging_results.csv` contains 40 aging spin tests. Their p values were pooled for the predeclared 64-test BH correction. All 64 q values are ≥ 0.06394. The smallest is the young-group, node-level Mesulam depth-contrast omnibus (spin p = 0.000999, q = 0.06394); its DK counterpart has p = 0.002997, q = 0.09590. Thus no primary atlas–outcome relationship passes joint q < 0.05. The five exploratory aging outcomes produce no q < 0.05 either. The lowest aging q is 0.15984 (DK layer-IV share partial correlation with PC2 change; spin p = 0.009990). These results do not support a corrected claim that a specific cortical type ages faster.

For A8 class-mean confidence intervals, 2,000 saved participant-bootstrap maps were used. Values with |Δ| > 20 were set missing only within the affected draw: 23 PC1, 43 PC2, and 6 PC3 node×draw values. The R9 model-A and model-B class intervals use 2,000 paired participant-bootstrap fits (seed 1969). One mixed Mesulam DK region, `lh_transversetemporal`, is excluded from categorical DK analyses, as specified before viewing outcomes.

## Post-hoc sensitivities

`sensitivity_results.csv` contains the separately BH-corrected 152 spin tests: 64 thickness-residualized (S1), 24 internal-depth (S2), and 64 observed-minus-V2-simulated (S3). None has q < 0.05; the minimum is 0.07592. The S3 paired V2 simulation covers 4,517 of 4,687 ico4 nodes; source-atlas missing values reduce the valid count further for some tests. The complete corrected class-mean/95% CI table is `sensitivity_class_means_fixed.csv`; its 72 S1 DK entries use region averaging before DK-level thickness residualization, matching the point-estimate order. All 342 class point estimates lie inside their 2,000-draw intervals. `sensitivity_dk_loo.csv` reports the S4 DK layer-IV leave-one-out range and most influential region for each of the eight outcomes and both Spearman specifications. Sensitivities are post hoc and do not modify the main 64-test family.

`FigS_A10_aging.pdf` summarizes PC1 and R9 A/B class means and layer-IV associations. The table retains PC2/PC3 reference outcomes. No causal or layer-specific inference is made.
