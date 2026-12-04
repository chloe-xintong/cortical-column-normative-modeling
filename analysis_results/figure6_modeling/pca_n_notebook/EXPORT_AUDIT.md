# PCA-N export audit

The notebook was executed top to bottom after the paper-style revision: 25 cells, zero execution errors, 10 embedded figure previews. All 10 registered figures have an editable-text PDF, a 300-dpi PNG, an English caption draft, a source/commit metadata JSON, and a plotting-data CSV.

- Widths read from the PDFs: 89 mm for single-column figures and 183 mm for double-column figures under the provisional Nature profile. All heights are at most 138 mm, below the 240 mm limit. Comparable two-panel plots are 183 × 64 mm; all three-row surface maps are 183 × 138 mm.
- PDF text is selectable. `pdffonts` reports embedded Nimbus Sans (Helvetica-compatible); Arial and Helvetica font files are not installed on this host. Review this substitution when the target journal is selected.
- All exported PDF text is English. PDF and PNG files share the same paper-size canvas; PNG metadata reports 300 dpi. The line plots and heatmaps retain vector artwork in PDF; surface plots retain vector geometry and editable labels.
- The existing project palette from `qc.publication_style` is used. Surface map colorbars are centered on zero for signed values, and paired comparisons share the same per-PC range. Values outside the indicated color range saturate. The inflated-surface view order is left lateral, left medial, right lateral, right medial.
- Figures marked `PRELIMINARY` show point estimates without the required bootstrap intervals. They are not ready for final inference. Figures with uncomputed dependencies remain described as pending in the notebook and have not been exported as results.

The target journal is still unspecified. Change `JOURNAL` in the notebook to `Elsevier` to regenerate 90/190 mm widths and uppercase panel labels before final submission if that profile applies.
