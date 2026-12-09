# Young PCA-N component validation matrix (post hoc)

Each cell gives node (N) and DK (D) results as estimate / two-sided spin p / BH q. For T1w/T2w and Mesulam, `adj` is the A10 thickness-controlled version. BH is calculated once across these 30 tests only. Mesulam estimates are weighted between-class mean squares; the other estimates are Spearman ρ. PC2/PC3 T1w/T2w estimates and 10,000-spin p values are reused from Amendment 5.

| Component | T1w/T2w | Mesulam | Young mean thickness |
|---|---|---|---|
| PC1 | N: 0.144 / 0.3628 / 0.7255<br>N adj: 0.063 / 0.6229 / 0.8495<br>D: 0.356 / 0.1464 / 0.3487<br>D adj: 0.145 / 0.4136 / 0.7596 | N: 40.097 / 0.0270 / 0.1157<br>N adj: 18.851 / 0.1254 / 0.3420<br>D: 1.101 / 0.0082 / 0.0410<br>D adj: 0.462 / 0.1043 / 0.3129 | N: -0.213 / 0.0399 / 0.1496<br>D: -0.429 / 0.0674 / 0.2246 |
| PC2 | N: 0.334 / 0.0001 / 0.0010<br>N adj: 0.388 / 0.0001 / 0.0010<br>D: 0.713 / 0.0009 / 0.0067<br>D adj: 0.691 / 0.0015 / 0.0090 | N: 1.122 / 0.8434 / 0.9077<br>N adj: 1.748 / 0.4811 / 0.7596<br>D: 0.060 / 0.1511 / 0.3487<br>D adj: 0.031 / 0.8208 / 0.9077 | N: 0.071 / 0.4781 / 0.7596<br>D: -0.307 / 0.1897 / 0.4065 |
| PC3 | N: -0.151 / 0.4528 / 0.7596<br>N adj: 0.040 / 0.8372 / 0.9077<br>D: -0.088 / 0.8071 / 0.9077<br>D adj: 0.038 / 0.8774 / 0.9077 | N: 0.424 / 0.5200 / 0.7801<br>N adj: 1.135 / 0.7215 / 0.9077<br>D: 0.017 / 0.8653 / 0.9077<br>D adj: 0.019 / 0.9996 / 0.9996 | N: 0.450 / 0.0001 / 0.0010<br>D: 0.202 / 0.5949 / 0.8495 |

Full precision, masks, unique spins, and reuse provenance are in `pc123_matrix_long.csv`.
