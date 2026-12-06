# V2 amendment b (2026-12-06; before the null tests and before any simulated age effect)

Fixed by the user before the V2 null tests were run and before any simulated age effect was computed or viewed.
Adds to `V2_AMENDMENT_2026-12-06.md` (`60b79a2`) and the earlier records; nothing else changes.

## 1. Blur support

Simulation is on the DWI grid after resampling FAST PVE (CSF, GM, WM) from the T1 grid. Voxel support
W = finite and S = f_CSF + f_GM + f_WM ≥ 0.5.

- **Version A (primary):** normalized convolution over W: blurred x = G(x·W) / G(W), defined where G(W) > 1e-6
  (x = MD for the primary blur, x = signal for the signal-blur sensitivity).
- **Version B (CSF completion):** the DWI brain mask (`<sid>_corrected_mean_b0_brain_mask.nii.gz`) is dilated by
  2 voxels (6-connectivity, 2 iterations). Within the dilated mask, voxels outside W are set to pure CSF (f_CSF = 1,
  f_GM = f_WM = 0, signal exp(−b·D_CSF)) and enter the blur. The B support is W_B = W ∪ dilated mask; inside W the
  B signal is as recorded on 2026-12-05 (fractions divided by S if 1 < S ≤ 1.01; missing mass assigned to CSF).
  Blur is normalized convolution over W_B.
- In both versions, column samples with nonfinite values or sampled S < 0.5 are missing (unchanged).
- Null (a) (GM = 1, WM = CSF = 0) applies to all supported voxels, including the B dilation ring, so the null
  signal is uniform. Null (b) (equal diffusivities) applies to all tissue including the ring.

## 2. Kernel

For each target effective FWHM (2.12 mm primary, 1.69 mm sensitivity), each of the 18 calibration participants
(Figure 4 FWHM participants in the 193-CN roster) gets an individually calibrated added-kernel FWHM, by linear
interpolation of their own grid (white noise → T1→DWI resampling → Gaussian → `3dFWHMx -acf`, O3 ribbon in brain).
The **median of the 18 individual kernels** is used for all 193 participants. The spread of the individual kernels
(range, IQR) and the effective FWHM measured with the median kernel are reported.

## 3. Reporting limitation

D_GM (0.720 × 10⁻³ mm²/s) ≈ D_WM (0.682 × 10⁻³ mm²/s) (`tissue_diffusivities.json`). The simulated age effect
therefore arises almost entirely from CSF mixing; the simulation does not test mixing with underlying white matter.
This is stated in the report.
