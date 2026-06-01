#!/usr/bin/env python3
"""
Figure 2A: Model Significance Panel
Wide, short format to sit above two-column path diagrams.
Lollipop style — intercepts (filled, phenotype-colored) vs slopes (open, neutral).
No bars. Clean spines. No label crowding. Journal-quality typography.
"""
import sys, numpy as np, shutil
sys.path.insert(0, '/sessions/brave-charming-carson/mnt/outputs/sci_viz')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D

plt.style.use('/sessions/brave-charming-carson/mnt/outputs/sci_viz/publication.mplstyle')
plt.rcParams.update({
    'font.family'      : 'sans-serif',
    'font.sans-serif'  : ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size'        : 9,
    'axes.labelsize'   : 9,
    'xtick.labelsize'  : 9,
    'ytick.labelsize'  : 8,
    'axes.linewidth'   : 0.6,
    'ytick.major.width': 0.6,
    'ytick.major.size' : 3,
    'figure.constrained_layout.use': False,
})

from figure_export import save_publication_figure

OUTDIR = '/sessions/brave-charming-carson/mnt/outputs'
BIODIR = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# ── Data ──────────────────────────────────────────────────────────────────
r_int = np.array([0.392, 0.244, 0.094])
p_int = np.array([0.0030, 0.0020, 0.3096])
r_slp = np.array([0.251, 0.151, 0.068])
# slopes all ns — not annotated

# ── Colors ────────────────────────────────────────────────────────────────
BLUE   = '#1B6CA8'   # CV1 / Deprivation
RED    = '#A63228'   # CV2 / Threat
GRAY   = '#707070'   # CV3
SLP_FC = '#FFFFFF'   # slopes: open circle fill
SLP_EC = '#AAAAAA'   # slopes: open circle edge
INT_COLS = [BLUE, RED, GRAY]

# ── Figure geometry ────────────────────────────────────────────────────────
# Wide + short to sit above two-column layout
fig, ax = plt.subplots(figsize=(9.5, 2.6))
plt.subplots_adjust(left=0.085, right=0.80, top=0.84, bottom=0.24)

# CV group x-positions; well spaced across the wide figure
x      = np.array([1.0, 2.6, 4.2])
d      = 0.18   # half-spacing between paired bars

# ── Draw bars ─────────────────────────────────────────────────────────────
bw = 0.26   # bar width
gap = 0.05  # gap between paired bars

for i in range(3):
    xi = x[i] - bw/2 - gap/2   # intercepts bar center
    xs = x[i] + bw/2 + gap/2   # slopes bar center

    # Intercepts bar — solid fill, phenotype color, thin black outline
    ax.bar(xi, r_int[i], width=bw, color=INT_COLS[i],
           edgecolor='#222222', linewidth=0.6, zorder=3)

    # Slopes bar — hatched, light fill, thin black outline
    ax.bar(xs, r_slp[i], width=bw, color='#E8E8E8',
           edgecolor='#222222', linewidth=0.6,
           hatch='////', zorder=3)

    # Significance stars — only for significant intercepts
    if p_int[i] < 0.001:
        stars = '***'
    elif p_int[i] < 0.01:
        stars = '**'
    elif p_int[i] < 0.05:
        stars = '*'
    else:
        stars = None

    if stars:
        ax.text(xi, r_int[i] + 0.018, stars, ha='center', va='bottom',
                fontsize=9.5, color=INT_COLS[i], fontweight='bold')

# ── Axes ──────────────────────────────────────────────────────────────────
ax.set_xlim(0.45, 4.85)
ax.set_ylim(0, 0.46)

# No x-axis spine; y-axis only
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_visible(False)
ax.spines['left'].set_color('#999999')

# Horizontal reference grid — very faint
ax.yaxis.grid(True, color='#EFEFEF', lw=0.5, zorder=0)
ax.set_axisbelow(True)

# A thin baseline at y=0
ax.axhline(0, color='#CCCCCC', lw=0.6, zorder=1)

ax.set_xticks(x)
ax.set_xticklabels(['CV1', 'CV2', 'CV3'], fontsize=9.5, color='#333333')
ax.tick_params(axis='x', length=0, pad=4)

ax.set_ylabel('Canonical\ncorrelation (r)', fontsize=8.5,
              color='#444444', linespacing=1.4)
ax.yaxis.set_major_locator(MultipleLocator(0.1))
ax.yaxis.set_minor_locator(MultipleLocator(0.05))

# Phenotype sub-labels: use ax.text in data coords so they track exactly
# with the x-tick labels, then offset below the axes via a negative y transform
for xi_data, label, col in zip(
        [x[0], x[1]],
        ['Deprivation Phenotype', 'Threat Phenotype'],
        [BLUE, RED]):
    ax.annotate(label,
                xy=(xi_data, 0), xycoords=('data', 'axes fraction'),
                xytext=(0, -28), textcoords='offset points',
                ha='center', va='top',
                fontsize=7.5, color=col, fontstyle='italic')

# ── Legend ────────────────────────────────────────────────────────────────
import matplotlib.patches as mpatches
legend_els = [
    mpatches.Patch(facecolor='#3A7CBF', edgecolor='#222222',
                   linewidth=0.6, label='Intercepts model  (baseline levels)'),
    mpatches.Patch(facecolor='#E8E8E8', edgecolor='#222222',
                   linewidth=0.6, hatch='////',
                   label='Slopes model  (change trajectories)'),
]
ax.legend(handles=legend_els, frameon=False, fontsize=8,
          loc='upper right', bbox_to_anchor=(1.27, 1.02),
          handletextpad=0.5, labelspacing=0.7,
          borderpad=0)

out = f'{OUTDIR}/fig2a_significance_v2.png'
save_publication_figure(fig, out, formats=['png', 'pdf'], dpi=300)
for ext in ['png', 'pdf']:
    shutil.copy(f'{OUTDIR}/fig2a_significance_v2.{ext}',
                f'{BIODIR}/Fig2a_Significance.{ext}')
print(f'Saved: {out}')
