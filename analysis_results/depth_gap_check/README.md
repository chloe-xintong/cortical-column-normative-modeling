# Depth gap check (2026-12-05)

Why ico4 full column gives ΔR² 0.519 (round 2 / density figure) vs 0.560 (R6), and depth gain 0.014 vs 0.033.

- `config_diff.md`: item-by-item config comparison.
- `alpha_by_run.csv`: α selected per outer fold (column mean, full column; both versions; both runs).
- `run_decomposition.py` / `summarize_decomposition.py` → `oof/<run>/`, `decomposition.csv` (primary only).
- `protocol_age.csv`: protocol vs age in the 193 R6 subjects.

Checks: G0 reproduces saved R6 (0.526685 / 0.559843; repeat-0 OOF max diff 8.6e-13, identical α).
G6 (all round-2 settings) reproduces saved round 2 (0.505606 / 0.519428, difference < 1e-6).

Main finding: D0343 (sex code 9, pending) is in the round-2 list and is encoded as sex = 8 by
`SUBJECT_SEX − 1`. Adding only D0343 to R6 (G2c) moves the gap from 0.033 to 0.008; D0343 alone
contributes −0.017 to the gap (its mean squared error 633 for full column vs 270 for column mean).
Adding back D0271/D0285 (valid sex, G2b) barely changes the gap (0.029). Protocol (G1) changes both
ΔR² by about −0.02 but not the gap; the α grid (G3) changes nothing; the stratified vs unstratified
splitter (G5) shifts both by about +0.01.
