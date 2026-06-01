#!/usr/bin/env python3
"""
Supplemental Figure: Structural Sensitivity CCA — refined bar style
Two panels (CV1 Threat, CV2 Deprivation).
Design goals: thinner bars, loading value annotations, muted palette,
small-caps section labels, clean spines, no heavy outlines.
"""
import sys, numpy as np, shutil
sys.path.insert(0, '/sessions/brave-charming-carson/mnt/outputs/sci_viz')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.ticker import MultipleLocator

plt.style.use('/sessions/brave-charming-carson/mnt/outputs/sci_viz/publication.mplstyle')
plt.rcParams.update({
    'font.family'       : 'sans-serif',
    'font.sans-serif'   : ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size'         : 9,
    'axes.labelsize'    : 9.5,
    'axes.titlesize'    : 9.5,
    'xtick.labelsize'   : 8.5,
    'ytick.labelsize'   : 9,
    'axes.linewidth'    : 0.6,
    'xtick.major.width' : 0.6,
    'xtick.major.size'  : 2.5,
    'figure.constrained_layout.use': False,
})

from figure_export import save_publication_figure

OUTDIR = '/sessions/brave-charming-carson/mnt/outputs'
BIODIR = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# ── Refined palette ───────────────────────────────────────────────────────
POS_C    = '#B5422A'   # muted terracotta
NEG_C    = '#2D6E9E'   # muted steel blue
POS_EDGE = '#8C3320'
NEG_EDGE = '#1F5070'
ZERO_COL = '#9B9EA4'
SEP_COL  = '#C8CBD0'
SEC_BIO  = '#3D5A80'
SEC_STR  = '#7B2D3E'

# ── Sign-corrected loadings ───────────────────────────────────────────────
cv1_bio = np.array([+0.324, +0.126, +0.175, +0.735, +0.541, -0.351, -0.464])
cv1_str = np.array([+0.961, +0.091, +0.279])

cv2_bio = np.array([-0.721, -0.553, -0.143, +0.449, -0.355, +0.034, +0.284])
cv2_str = np.array([-0.154, +0.842, +0.538])

bio_names = ['mtDNA CN', 'Telomere Length', 'Cortisol AUC',
             'BMI', 'Pubertal Stage', 'Cortical Thickness', 'Surface Area']
str_names = ['Cumul. Stress & Trauma', 'Low Parental Support',
             'Neighborhood Disadvantage']

def sorted_section(names, loads):
    idx = np.argsort(np.abs(loads))
    return [names[i] for i in idx], loads[idx]

bio_labels, cv1_bio_s = sorted_section(bio_names, cv1_bio)
str_labels, cv1_str_s = sorted_section(str_names, cv1_str)
_,          cv2_bio_s = sorted_section(bio_names, cv2_bio)  # same order as CV1
# re-apply bio_ord to cv2
bio_ord = np.argsort(np.abs(cv1_bio))
str_ord = np.argsort(np.abs(cv1_str))
cv2_bio_s = cv2_bio[bio_ord]
cv2_str_s = cv2_str[str_ord]

n_bio = len(bio_labels)
n_str = len(str_labels)
GAP   = 1.5
BAR_H = 0.44

bio_y = np.arange(n_bio, dtype=float)
str_y = np.arange(n_str, dtype=float) + n_bio + GAP
sep_y = n_bio - 0.5 + GAP / 2

all_y      = list(bio_y) + list(str_y)
all_labels = bio_labels + str_labels

# ── Panel drawing ─────────────────────────────────────────────────────────
def draw_panel(ax, bio_vals, str_vals, title, show_ylabels=True):
    # Subtle alternating row tints
    for i, y in enumerate(list(bio_y) + list(str_y)):
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color='#F5F6F7', zorder=0, lw=0)

    # Bars — biomarkers
    for y, v in zip(bio_y, bio_vals):
        c = POS_C if v >= 0 else NEG_C
        e = POS_EDGE if v >= 0 else NEG_EDGE
        ax.barh(y, v, height=BAR_H, color=c, edgecolor=e,
                linewidth=0.4, zorder=2)
        # Value annotation
        offset = 0.035 if v >= 0 else -0.035
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + offset, y, f'{v:+.2f}', va='center', ha=ha,
                fontsize=7.2, color='#4A4A4A', zorder=3)

    # Bars — stress
    for y, v in zip(str_y, str_vals):
        c = POS_C if v >= 0 else NEG_C
        e = POS_EDGE if v >= 0 else NEG_EDGE
        ax.barh(y, v, height=BAR_H, color=c, edgecolor=e,
                linewidth=0.4, zorder=2)
        offset = 0.035 if v >= 0 else -0.035
        ha = 'left' if v >= 0 else 'right'
        ax.text(v + offset, y, f'{v:+.2f}', va='center', ha=ha,
                fontsize=7.2, color='#4A4A4A', zorder=3)

    # Zero line — thin, neutral
    ax.axvline(0, color=ZERO_COL, lw=0.8, zorder=3)

    # Section divider — very subtle
    ax.axhline(sep_y, color=SEP_COL, lw=0.9, ls=(0, (4, 3)), zorder=1)

    # Section labels — small, above each group, left-aligned to axis
    ax.text(0.01, str_y[-1] + 0.68, 'STRESS PREDICTORS',
            fontsize=7.2, color=SEC_STR, fontweight='bold',
            va='bottom', ha='left', transform=ax.get_yaxis_transform())
    ax.text(0.01, bio_y[-1] + 0.68, 'AGING BIOMARKERS',
            fontsize=7.2, color=SEC_BIO, fontweight='bold',
            va='bottom', ha='left', transform=ax.get_yaxis_transform())

    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-0.6, str_y[-1] + 0.9)

    ax.set_yticks(all_y)
    if show_ylabels:
        ax.set_yticklabels(all_labels, fontsize=9)
    else:
        ax.set_yticklabels(['' for _ in all_labels])

    ax.set_xlabel('Canonical loading', fontsize=9.5)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_minor_locator(MultipleLocator(0.25))

    # Spine cleanup — keep only bottom
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)

    ax.set_title(title, fontsize=9.5, fontweight='bold', pad=10, loc='center')

# ── Figure ────────────────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
plt.subplots_adjust(left=0.17, right=0.97, top=0.88, bottom=0.13, wspace=0.48)

draw_panel(ax1, cv1_bio_s, cv1_str_s,
           'CV1: Threat — Metabolic/Pubertal Aging\n(r = 0.374, p = .016)',
           show_ylabels=True)
draw_panel(ax2, cv2_bio_s, cv2_str_s,
           'CV2: Deprivation — Cellular Aging\n(r = 0.285, p = .002)',
           show_ylabels=False)

# Legend — minimal, bottom center
legend_els = [
    Patch(facecolor=POS_C, edgecolor=POS_EDGE, linewidth=0.4, label='Positive loading'),
    Patch(facecolor=NEG_C, edgecolor=NEG_EDGE, linewidth=0.4, label='Negative loading'),
]
fig.legend(handles=legend_els, frameon=False, fontsize=8.5,
           loc='lower center', bbox_to_anchor=(0.57, -0.01), ncol=2,
           handlelength=1.2, handletextpad=0.5, columnspacing=1.2)

out = f'{OUTDIR}/supp_fig_structural_sensitivity_cca_v3.png'
save_publication_figure(fig, out, formats=['png', 'pdf'], dpi=300)
for ext in ['png', 'pdf']:
    shutil.copy(f'{OUTDIR}/supp_fig_structural_sensitivity_cca_v3.{ext}',
                f'{BIODIR}/Supp_Fig_Structural_Sensitivity_CCA.{ext}')
print(f'Saved: {out}')
