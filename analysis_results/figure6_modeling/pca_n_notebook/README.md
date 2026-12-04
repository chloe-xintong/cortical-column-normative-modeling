# PCA-N model notebook for Figure 6

Open `PCA_N_model.ipynb` from the repository root and run top to bottom. It reads frozen PCA-N outputs and new NM-PCA point estimates without modifying either source. The first code cell verifies the frozen PC2 loading orientation and checks that old negative PC2 T values match the new positive values after multiplication by −1. It aborts before plotting if the check fails. All new plots state that positive PC2 means outer MD exceeds inner MD.

Figures are exported into `figures/` with names `S{section}_{original-or-NEW}_{shortname}.png`; `figure_manifest.csv` records whether each is `FINAL` or `PRELIMINARY`. Every brain map uses fsaverage inflated surfaces with left/right lateral and medial views. Signed PC score, T, and Δ maps use `coolwarm` consistently; projection residual uses `magma`, and calibration coverage uses `viridis`.

Implemented from available results: A1–A2, B1, C1–C3, D1–D2 point estimates, D4 mean curves, and D7 point Δ maps. C2 recomputes young-CN LOO z once and caches `young_loo_z.npy` locally because the frozen PCA-N run saved only the calibration summary. These figures are status-labelled; point estimates have no bootstrap intervals.

Deferred inside the notebook, with explicit dependencies: A3 (N1 thickness method), A4 (unified task-3 rerun plus N1), C4 (PCA-N versus M01u supplementary comparison; raw MLL across 3 PC versus 21 depths is not directly comparable), C5 (region choice and predictive centiles), D3/D5/D6 (A3/A8 bootstrap and region inference), D8 (full direction check), and D9 (A9 after A8 bootstrap). D10 performs a local atlas availability check only; no atlas was found in the repository, and full A10 execution remains deferred. The proposed IPBN section is outside this notebook.

`PCA_N_model.executed.ipynb` is the validated run (25 cells, no execution errors). Each plotting cell both saves its PNG and displays it inline, so the executed notebook opens with figures visible. The 10 exported PNGs and `figure_manifest.csv` are committed even though the repository normally ignores `figures/`; the 4 MB `young_loo_z.npy` cache is local only and is regenerated when absent.

The A10 availability cell uses Python's `os.walk` and skips inaccessible directories; it does not launch `rg` or any other external command. This keeps the notebook runnable in kernels where subprocess execution is restricted.

To execute with a Jupyter kernel in this environment, set `JUPYTER_CONFIG_DIR`, `JUPYTER_DATA_DIR`, `JUPYTER_RUNTIME_DIR`, `MPLCONFIGDIR` and `XDG_CACHE_HOME` to writable paths under `/tmp`. Kernel startup needs local socket access.
