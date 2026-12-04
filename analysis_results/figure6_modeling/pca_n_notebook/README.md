# PCA-N figures for Paper 1

Open `PCA_N_model.ipynb` from the repository root and run top to bottom. `PCA_N_model.executed.ipynb` contains the validated run and embedded previews. The notebook reads frozen PCA-N and NM-PCA results without overwriting them. Its first cell checks the PC2 convention: positive means higher mean diffusivity (MD) in outer than inner cortex.

## Style and exports

Colors come from the existing `qc.publication_style` palette. PC1/PC2/PC3 lines use the project's blue/red/orange, with distinct line styles and markers. Signed brain maps use the existing `project_diverging` colormap; calibration heatmaps use `project_blue`. Four fsaverage inflated views always appear in left-lateral, left-medial, right-lateral, right-medial order. Missing or medial-wall nodes are gray, signed scales are symmetric around zero, and comparable maps share a color range.

`paper_style.py` holds the typography and export rules. The current `JOURNAL = 'Nature'` setting is provisional: single-column plots are 89 mm wide and double-column plots 183 mm wide. Set `JOURNAL = 'Elsevier'` to use 90 and 190 mm with uppercase panel labels after the target journal is chosen. Arial and Helvetica are absent from this host; Matplotlib uses the installed Helvetica-compatible Nimbus Sans, embedded as editable text in the PDFs. This font substitution should be checked against final journal requirements.

Each completed figure exports `Fig...pdf` and a 300 dpi `Fig...png`, an English `.caption.txt` draft and `.caption.json` with source paths, source commit, sample size, and confidence interval method, plus the plotting table in `figures/data/`. `figures/figure_manifest.csv` lists all exports. Surface map PDFs keep text editable and the surface geometry as vector content. Status is `FINAL` or `PRELIMINARY`; pending figures are described in the notebook and are not exported as results.

Implemented: A1–A2, B1, C1–C3, D1–D2 point estimates, D4 mean curves, and D7 point delta maps. C2 recomputes young-CN leave-one-out Z once and caches `young_loo_z.npy` locally; that cache is regenerated when absent and is not committed.

Pending: A3 (N1 thickness method), A4 (unified task-3 rerun and N1), C4 (PCA-N versus M01u supplementary comparison; raw MLL across 3 PCs and 21 depths is not directly comparable), C5 (region choice and predictive centiles), D3/D5/D6 (A3/A8 bootstrap and regional inference), D8 (full direction check), and D9 (A9 after A8 bootstrap). D10 performs a local atlas availability check only; full A10 and IPBN remain deferred.

The A10 availability cell uses Python `os.walk` and skips inaccessible directories; it does not launch external commands. If a Jupyter kernel needs writable configuration directories in this environment, set `JUPYTER_CONFIG_DIR`, `JUPYTER_DATA_DIR`, `JUPYTER_RUNTIME_DIR`, `MPLCONFIGDIR`, and `XDG_CACHE_HOME` under `/tmp`.
