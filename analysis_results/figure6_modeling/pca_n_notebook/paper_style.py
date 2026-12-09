"""Paper 1 figure style and export helpers for the PCA-N notebook."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from qc.publication_style import CMAP_DIVERGING, CMAP_SEQUENTIAL, PALETTE

MM = 1 / 25.4
WIDTH_MM = {"Nature": {"single": 89, "one_half": 128, "double": 183},
            "Elsevier": {"single": 90, "one_half": 140, "double": 190}}
PANEL_CASE = {"Nature": "lower", "Elsevier": "upper"}
# Canonical Paper 1 palette: blue, orange, red for PC1, PC2, PC3.
LINE_COLORS = tuple(PALETTE[k] for k in ("blue", "orange", "red"))
SURFACE_CMAP = mpl.colormaps["RdBu_r"].copy()
SURFACE_CMAP.set_bad(PALETTE["missing"])
LINE_STYLES = ("-", "--", ":")
MARKERS = ("o", "s", "^")


def configure(journal="Nature"):
    if journal not in WIDTH_MM:
        raise ValueError(f"Unknown journal profile: {journal}")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": .5, "lines.linewidth": .85, "lines.markersize": 3.3,
        "xtick.major.width": .5, "ytick.major.width": .5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "none", "savefig.dpi": 300,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "figure.constrained_layout.use": False,
    })
    return WIDTH_MM[journal]


def panel_labels(fig, axes, journal="Nature"):
    labels = "abcdefghijklmnopqrstuvwxyz" if PANEL_CASE[journal] == "lower" else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i, ax in enumerate(np.ravel(axes)):
        ax.text(-.13, 1.04, labels[i], transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="left")


def export(fig, stem, out: Path, *, status, caption, data: pd.DataFrame,
           sources, n, ci_method="none", journal="Nature", figure_id=None,
           source_commits=None, surface=False):
    """Export vector PDF, 300-dpi PNG, data CSV, and English caption metadata."""
    if status not in {"FINAL", "PRELIMINARY"}:
        raise ValueError(status)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(exist_ok=True)
    if fig.get_figwidth() / MM > WIDTH_MM[journal]["double"] + .1:
        raise ValueError("Figure exceeds selected double-column width")
    if fig.get_figheight() / MM > 240:
        raise ValueError("Figure exceeds 240 mm maximum height")
    for ax in fig.axes:
        if ax.name != "3d" and not hasattr(ax, "_colorbar"):
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(False)
    fig.text(.985, .005, status.lower(), ha="right", va="bottom", fontsize=7, color=PALETTE["gray"])
    fig.savefig(out / f"{stem}.pdf", bbox_inches=None, pad_inches=0)
    fig.savefig(out / f"{stem}.png", dpi=300, bbox_inches=None, pad_inches=0)
    data.to_csv(out / "data" / f"{stem}.csv", index=False)
    info = {"figure": stem, "figure_id": figure_id or stem.split("_")[0], "status": status,
            "journal_profile": journal, "width_mm": round(fig.get_figwidth() / MM, 2),
            "height_mm": round(fig.get_figheight() / MM, 2), "n": n,
            "ci_method": ci_method, "caption": caption,
            "sources": [str(s) for s in sources], "source_commits": source_commits or {},
            "pc2_convention": "positive = higher MD in outer than inner cortex",
            "surface_saturation": "Values outside each colorbar range are saturated; masked nodes are gray."}
    (out / f"{stem}.caption.json").write_text(json.dumps(info, indent=2))
    interval = "No confidence interval is shown." if ci_method == "none" else f"95% CI: {ci_method}."
    extra = " Values outside the plotted color range are saturated; masked cortical nodes are gray." if surface else ""
    (out / f"{stem}.caption.txt").write_text(
        f"{caption.strip()} n = {n}. {interval} Principal component (PC); mean diffusivity (MD); "
        f"cognitively normal (CN). PC2 positive = higher MD in outer than inner cortex.{extra}\n")
    plt.close(fig)
    return out / f"{stem}.png"


def surface_figure(stem, rows, metadata, out, *, colorbar_label, status, caption,
                   sources, n, journal="Nature", signed=True, shared_vmax=None,
                   shared_vmin=None, source_commits=None):
    """Render rows of four fsaverage inflated views with a labeled colorbar."""
    import nibabel.freesurfer as fs
    from nilearn import plotting

    surf = Path("/home/apps/freesurfer/subjects/fsaverage4/surf")
    views = (("lh", "lateral"), ("lh", "medial"),
             ("rh", "lateral"), ("rh", "medial"))
    if shared_vmax is None:
        values = np.concatenate([np.asarray(r[1])[np.isfinite(r[1])] for r in rows])
        shared_vmax = float(np.quantile(np.abs(values), .99))
    limits = np.broadcast_to(np.asarray(shared_vmax, dtype=float), (len(rows),))
    lower = (-limits if signed else np.zeros_like(limits)) if shared_vmin is None else np.broadcast_to(np.asarray(shared_vmin, dtype=float), (len(rows),))
    if not np.all(np.isfinite(limits) & np.isfinite(lower) & (lower < limits)):
        raise ValueError("Invalid surface color range")
    # Layout matches the Paper 1 summary notebook (pcan_surface_rows): view titles on top,
    # row label at left, compact rows, short per-row colorbars, 6–7 pt text.
    fig = plt.figure(figsize=(WIDTH_MM[journal]["double"] * MM, (10 + 24 * len(rows)) * MM))
    gs = fig.add_gridspec(len(rows), 5, width_ratios=[1, 1, 1, 1, .05],
                          left=.05, right=.92, top=.95, bottom=.02, wspace=0, hspace=0)
    cmap = SURFACE_CMAP
    for i, (label, vals) in enumerate(rows):
        vals = np.asarray(vals)
        vmax = float(limits[i])
        vmin = float(lower[i])
        for j, (hemi, view) in enumerate(views):
            ax = fig.add_subplot(gs[i, j], projection="3d")
            sulc = fs.read_morph_data(surf / f"{hemi}.sulc")
            data = np.full(len(sulc), np.nan)
            mask = metadata.hemisphere.eq(hemi).to_numpy()
            data[metadata.loc[mask, "ico_node_id"].to_numpy(int)] = vals[mask]
            plotting.plot_surf_stat_map(
                str(surf / f"{hemi}.inflated"), np.nan_to_num(data),
                hemi="left" if hemi == "lh" else "right", view=view,
                bg_map=sulc, cmap=cmap, vmax=vmax,
                vmin=vmin,
                threshold=1e-12, symmetric_cbar=signed and shared_vmin is None,
                colorbar=False, axes=ax, figure=fig)
            ax.set_box_aspect(None, zoom=1.45)
            for coll in ax.collections:
                coll.set_rasterized(True)
            if i == 0:
                ax.text2D(.5, 1.0, ("Left lateral", "Left medial", "Right lateral", "Right medial")[j],
                          transform=ax.transAxes, ha="center", fontsize=6)
            if j == 0:
                ax.text2D(-.05, .5, label, transform=ax.transAxes,
                          rotation=90, va="center", ha="center", fontsize=7)
        cax = fig.add_subplot(gs[i, 4])
        pos = cax.get_position()
        cax.set_position([pos.x0, pos.y0 + pos.height * .15, pos.width, pos.height * .7])
        norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax) if signed and shared_vmin is None else mpl.colors.Normalize(vmin, vmax)
        cb = mpl.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="vertical", extend="both")
        if len(colorbar_label) <= 24:
            cb.set_label(colorbar_label, fontsize=6)
        cb.ax.tick_params(labelsize=6, width=.5, length=2)
        cb.outline.set_linewidth(.5)
    if len(colorbar_label) > 24:
        fig.text(.5, .005, colorbar_label, ha="center", va="bottom", fontsize=6)
    df = pd.DataFrame({"node_position": np.arange(len(rows[0][1])),
                       **{str(label): np.asarray(vals) for label, vals in rows}})
    return export(fig, stem, out, status=status, caption=caption, data=df,
                  sources=sources, n=n, journal=journal, source_commits=source_commits,
                  surface=True)
