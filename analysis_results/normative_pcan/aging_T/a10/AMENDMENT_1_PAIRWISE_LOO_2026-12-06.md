# A10 amendment 1: pairwise class spin tests and DK leave-one-out (2026-12-06)

Post hoc additions, requested **after** the Step-2 baseline results and `FigS_A10_baseline` had been viewed
(commit 01c43a2). Not part of the frozen plan (`PLAN.md`, 3a64986) and **not** part of the 64-test BH family; that
family, its tests and its q values are unchanged. Both analyses are labelled post hoc wherever reported.

## 1. Pairwise class contrasts with spin p (young depth contrast only)
- Outcome: Step-2 young depth contrast (outer 20–35% − inner 65–80% raw MD), node and DK levels.
- Pairs: all 10 von Economo pairs and all 6 Mesulam pairs, so 32 tests in total (16 pairs × 2 levels).
- Statistic: difference of class means (equal weight per spatial unit, as for the class means in the figure).
- Null: the same 1,000 rotations (seed 20261209), the same masks and the same nearest-coordinate label reassignment as the omnibus tests;
  DK `mixed` region excluded. Two-sided: |null − median(null)| ≥ |obs − median(null)|; p = (1 + count)/(1 + 1,000).
- Multiplicity: BH-FDR within these 32 tests only (`q_BH_pairwise32`).
- Subject-bootstrap 95% CIs of each difference from the Step-2 draws (seed 20261206) are reported alongside; they
  reflect participant uncertainty only, the spin p reflects spatial autocorrelation.

## 2. DK leave-one-out for the layer-IV Spearman correlation
- Young depth contrast vs BigBrain layer-IV share at DK level (reported ρ = 0.511, spin p = 0.034).
- Drop each of the 68 regions in turn; recompute ρ and spin p with the same rotations (spun over the remaining 67 regions).
- Report the full range, the region whose removal changes ρ most, and specifically the region with the largest
  layer-IV share (~0.30). Sensitivity only; the reported test is not replaced.

## Figure changes (presentation only)
Legend moved outside the data; von Economo y order agranular → frontal → parietal → polar → granular; Mesulam order
idiotypic → unimodal → heteromodal → paralimbic; omnibus spin p shown per panel; caption states that error bars are
95% percentile CIs from 2,000 subject bootstrap draws.

## Results (run after this record was committed as 4ecf928; `scripts/run_amendment1.py`)
Files: `amendment1_pairwise_spin.csv`, `amendment1_dk_loo.csv`.

**Pairwise (q = BH within 32).** Every bootstrap CI that excludes 0 does not make a spin-significant difference:
participant uncertainty is small and spatial autocorrelation dominates.
- q < 0.05: node frontal vs granular (Δ −0.061, p 0.002, q 0.032); node idiotypic vs paralimbic (0.088, p 0.001,
  q 0.032); DK idiotypic vs paralimbic (0.109, p 0.003, q 0.032).
- q 0.05–0.10: node agranular vs granular, granular vs parietal, heteromodal vs idiotypic, idiotypic vs unimodal
  (q 0.055); DK idiotypic vs unimodal (q 0.092).
- All other pairs have q > 0.10, including every von Economo pair at DK level (smallest q 0.125).

**DK leave-one-out (layer-IV ρ, reported ρ 0.511, p 0.034).** ρ range 0.489–0.555, and no single region drives the
correlation. The highest layer-IV point (0.30) is rh_pericalcarine; dropping it gives ρ 0.489, p 0.047. Spin p over
all 68 drops ranges 0.017–0.052; it is > 0.05 only when rh_lingual is dropped (0.052). The five largest ρ decreases
are all occipital visual regions (pericalcarine, lingual, cuneus). The DK association is therefore stable in size but
borderline in spatial significance, carried by the visual cortex as a group rather than by one point.

**Figure** `FigS_A10_baseline` redrawn as specified above.
Caption: Error bars are 95% percentile CIs from 2,000 subject bootstrap draws of the 37 young participants, so they
reflect participant uncertainty only. Spatial inference uses the omnibus spin tests in the panel titles (1,000
rotations) and post hoc pairwise spin tests (`amendment1_pairwise_spin.csv`).
