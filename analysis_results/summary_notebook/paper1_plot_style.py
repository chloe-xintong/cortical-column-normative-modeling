"""Paper 1 figure export defaults and shared colour definitions."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

PAL = {
    'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73',
    'dark_green': '#006F52', 'reference': '#999999',
    'partial_volume': '#999999', 'missing': '#EEEEEE',
}
VON_ECONOMO = ('agranular', 'frontal', 'parietal', 'polar', 'granular')
MESULAM = ('idiotypic', 'unimodal', 'heteromodal', 'paralimbic')
CMAP_DIVERGING = mpl.colors.LinearSegmentedColormap.from_list('okabe_div', ['#0072B2', '#FFFFFF', '#D55E00'], N=257)
CMAP_SEQUENTIAL = 'cividis'

MM = 1 / 25.4
JOURNAL = 'nature'  # Switch to 'elsevier' when the target journal is fixed.
WIDTH_MM = {'nature': {'single': 89, 'medium': 128, 'double': 183},
            'elsevier': {'single': 90, 'medium': 140, 'double': 190}}

def configure(journal=JOURNAL):
    if journal not in WIDTH_MM:
        raise ValueError(journal)
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.titlesize': 7, 'axes.labelsize': 7,
        'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
        'axes.linewidth': .5, 'lines.linewidth': .75,
        'xtick.major.width': .5, 'ytick.major.width': .5,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.dpi': 300,
        'savefig.bbox': 'tight', 'savefig.pad_inches': .02,
    })

def figure(width='single', height_mm=65, journal=JOURNAL, **kwargs):
    if height_mm > 240:
        raise ValueError('Figure height exceeds 240 mm')
    return plt.subplots(figsize=(WIDTH_MM[journal][width] * MM, height_mm * MM), **kwargs)

def panel_labels(axes, journal=JOURNAL):
    seq = 'abcdefghijklmnopqrstuvwxyz' if journal == 'nature' else 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for i, ax in enumerate(axes):
        ax.text(-.12, 1.03, seq[i], transform=ax.transAxes,
                fontsize=8, fontweight='bold', va='bottom', ha='left')

def export(fig, stem, directory, preview_dpi=300):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / (stem + '.pdf'))
    fig.savefig(directory / (stem + '.svg'))
    fig.savefig(directory / (stem + '.png'), dpi=preview_dpi)
