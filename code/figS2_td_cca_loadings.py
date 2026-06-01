#!/usr/bin/env python3
"""
Supplemental Figure: Theory-driven CV2 (Threat) canonical loadings
Wider/landscape format, no background shading, ytick labels, sorted by |loading|
"""
import sys, numpy as np
sys.path.insert(0, '/sessions/brave-charming-carson/mnt/outputs/sci_viz')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.style.use('/sessions/brave-charming-carson/mnt/outputs/sci_viz/publication.mplstyle')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3.5,
    'figure.constrained_layout.use': False,
})

from figure_export import save_publication_figure

OUTDIR = '/sessions/brave-charming-carson/mnt/outputs'

POS_C = '#D6604D'
NEG_C = '#4393C3'
SEC_RED  = '#C0392B'
SEC_BLUE = '#2166AC'

# ── Data ──────────────────────────────────────────────────────────────────
bio_names  = ['mtDNA CN', 'Telomere Length', 'Cortisol AUC',
              'BMI', 'Pubertal Stage', 'Brain Age Gap']
bio_loads  = np.array([-0.213, -0.064, -0.051, 0.930, 0.381, 0.506])

str_names  = ['Deprivation Composite', 'Threat Composite']
str_loads  = np.array([-0.072, 0.964])

# Sort each section by |loading| ascending (smallest bar at top of section)
bio_ord = np.argsort(np.abs(bio_loads))
str_ord = np.argsort(np.abs(str_loads))

bio_vals   = bio_loads[bio_ord]
bio_labels = [bio_names[i] for i in bio_ord]
str_vals   = str_loads[str_ord]
str_labels = [str_names[i] for i in str_ord]

n_bio = len(bio_vals)
n_str = len(str_vals)

# y positions: bio section at bottom, gap, stress section at top
GAP   = 1.4
bio_y = np.arange(n_bio, dtype=float)          # 0..5
str_y = np.arange(n_str, dtype=float) + n_bio + GAP   # 7.4, 8.4
sep_y = n_bio - 0.5 + GAP / 2                  # between sections

all_y      = list(bio_y) + list(str_y)
all_labels = bio_labels + str_labels

# ── Figure ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6.5, 3.8))
plt.subplots_adjust(left=0.26, right=0.97, top=0.88, bottom=0.14)

bar_h = 0.62

for y, v in zip(bio_y, bio_vals):
    ax.barh(y, v, height=bar_h, color=POS_C if v >= 0 else NEG_C,
            edgecolor='white', lw=0.3)

for y, v in zip(str_y, str_vals):
    ax.barh(y, v, height=bar_h, color=POS_C if v >= 0 else NEG_C,
            edgecolor='white', lw=0.3)

# Zero line
ax.axvline(0, color='#666666', lw=0.8, zorder=3)

# Separator
ax.axhline(sep_y, color='#BBBBBB', lw=0.9, linestyle='--')

# Section labels above each group
ax.text(0.01, str_y[-1] + 0.72, 'STRESS PREDICTORS',
        fontsize=8, color=SEC_RED, fontweight='bold',
        va='bottom', ha='left', transform=ax.get_yaxis_transform())
ax.text(0.01, bio_y[-1] + 0.72, 'AGING BIOMARKERS',
        fontsize=8, color=SEC_BLUE, fontweight='bold',
        va='bottom', ha='left', transform=ax.get_yaxis_transform())

# y-axis tick labels
ax.set_yticks(all_y)
ax.set_yticklabels(all_labels, fontsize=9)
ax.set_xlim(-1.08, 1.08)
ax.set_ylim(-0.55, str_y[-1] + 1.1)

ax.set_xlabel('Canonical Loading', fontsize=10)
ax.xaxis.set_major_locator(plt.MultipleLocator(0.5))
ax.xaxis.set_minor_locator(plt.MultipleLocator(0.25))
ax.set_title('Theory-Driven CV2: Threat Canonical Loadings  (r = 0.21, p = .003)',
             fontsize=9.5, fontweight='bold', pad=8)

# Legend
legend_els = [Patch(facecolor=POS_C, edgecolor='white', label='Positive loading'),
              Patch(facecolor=NEG_C, edgecolor='white', label='Negative loading')]
ax.legend(handles=legend_els, frameon=False, fontsize=8.5,
          loc='lower right', bbox_to_anchor=(1.0, 0.06))

out = f'{OUTDIR}/supp_fig_td_cca_cv2.png'
save_publication_figure(fig, out, formats=['png', 'pdf'], dpi=300)
print(f'Saved: {out}')
