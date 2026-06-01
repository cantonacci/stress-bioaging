#!/usr/bin/env python3
"""
Figure 3 — Forest plot: each biomarker regressed simultaneously on PC1, PC2, PC3.
Standardized betas ± 95% CI.

Style: matches Figure 2 aesthetic (Arial/sans-serif, CV phenotype colors for PCs).
PC1 (Cumulative Stress & Trauma) → CV2 crimson  #A63228  [threat]
PC2 (Low Parental Support)       → CV1 blue     #1B6CA8  [deprivation]
PC3 (Neighborhood Disadvantage)  → neutral teal  #2E7D6B

Significance encoding (marker fill):
  p < .01   → full phenotype color (opaque)
  p < .05   → lighter shade
  p < .10   → even lighter
  ns        → gray
"""
import sys, numpy as np, pandas as pd, shutil
sys.path.insert(0, '/sessions/brave-charming-carson/mnt/outputs/sci_viz')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import statsmodels.api as sm
from figure_export import save_publication_figure

plt.rcParams.update({
    'font.family'      : 'sans-serif',
    'font.sans-serif'  : ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size'        : 9,
    'axes.linewidth'   : 0.6,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'xtick.major.size' : 3,
    'ytick.major.size' : 3,
    'figure.facecolor' : 'white',
    'axes.facecolor'   : 'white',
    'figure.constrained_layout.use': False,
})

DATA   = '/sessions/brave-charming-carson/mnt/BioAgingComposite'
OUTDIR = '/sessions/brave-charming-carson/mnt/outputs'
BIODIR = DATA

# ── Colors ────────────────────────────────────────────────────────────────
PC_COLORS = {
    'PC1': '#A63228',   # threat/cumulative stress → CV2 crimson
    'PC2': '#1B6CA8',   # deprivation/low parental support → CV1 blue
    'PC3': '#2E7D6B',   # neighborhood disadvantage → teal
}
PC_LABELS = {
    'PC1': 'PC1: Cumulative Stress & Trauma',
    'PC2': 'PC2: Low Parental Support',
    'PC3': 'PC3: Neighborhood Disadvantage',
}

def sig_alpha(p):
    """Return (fill_alpha, edge_alpha) based on p-value."""
    if   p < 0.01:  return 1.00, 1.00
    elif p < 0.05:  return 0.65, 0.80
    elif p < 0.10:  return 0.35, 0.60
    else:           return 0.00, 0.45   # ns: open circle, muted edge

# ── Biomarkers to plot (display order top→bottom matches original Fig 3) ──
BIO_SPECS = [
    ('t1_BMI',              'BMI'),
    ('t1_Tanner',           'Pubertal Stage'),
    ('t1_mtdna',            'mtDNA Copy Number'),
    ('t1_BrainAgeGap_Resid','Brain Age Gap'),
    ('t1_cort_AUC',         'Cortisol AUC'),
    ('t1_telo',             'Telomere Length'),
]
PC_COLS = ['PC1', 'PC2', 'PC3']

# ── Load data ─────────────────────────────────────────────────────────────
df = (pd.read_csv(f'{DATA}/intercepts_final.csv')
        .merge(pd.read_csv(f'{DATA}/stress_pcs_final.csv'), on='SubID'))

# ── Run regressions ───────────────────────────────────────────────────────
results = []
for col, label in BIO_SPECS:
    sub = df[[col] + PC_COLS].dropna()
    y_raw = sub[col].values
    X_raw = sub[PC_COLS].values

    # Standardize y by SD only (per figure note); leave PCs in raw units
    y_sd  = y_raw.std(ddof=1)
    y     = y_raw / y_sd

    X_df  = pd.DataFrame(X_raw, columns=PC_COLS)
    X_fit = sm.add_constant(X_df)

    model = sm.OLS(y, X_fit).fit()
    r2    = model.rsquared
    n     = len(y)

    for pc in PC_COLS:
        beta = model.params[pc]
        ci   = model.conf_int(alpha=0.05).loc[pc]
        p    = model.pvalues[pc]
        results.append({
            'biomarker': label, 'col': col, 'PC': pc,
            'beta': beta, 'ci_lo': ci[0], 'ci_hi': ci[1],
            'p': p, 'r2': r2, 'n': n,
        })
        print(f'{label:28s} {pc}  β={beta:+.3f}  [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={p:.3f}  R²={r2:.3f}')

res_df = pd.DataFrame(results)

# ── Layout ────────────────────────────────────────────────────────────────
N_BIO  = len(BIO_SPECS)
N_PC   = len(PC_COLS)

# Each biomarker group occupies a "slot"; PCs are offset within it
BIO_GAP   = 1.20   # vertical spacing between biomarker groups (in plot units)
PC_OFFSET = 0.22   # spacing between PC rows within a group

FIG_W, FIG_H = 7.5, 8.5
L, R = 0.28, 0.98
T, B = 0.96, 0.10

fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
plt.subplots_adjust(left=L, right=R, top=T, bottom=B)

# Y positions: biomarkers top→bottom
bio_centers = {}
for i, (col, label) in enumerate(BIO_SPECS):
    bio_centers[label] = (N_BIO - 1 - i) * BIO_GAP

# ── Alternating row backgrounds ───────────────────────────────────────────
for i, (col, label) in enumerate(BIO_SPECS):
    yc   = bio_centers[label]
    ylo  = yc - BIO_GAP / 2 + 0.02
    yhi  = yc + BIO_GAP / 2 - 0.02
    col_bg = '#F7F7F7' if i % 2 == 0 else 'white'
    ax.axhspan(ylo, yhi, facecolor=col_bg, edgecolor='none', zorder=0)

# ── Zero reference line ───────────────────────────────────────────────────
ax.axvline(0, color='#999999', lw=0.8, ls='--', zorder=1)

# ── Plot each PC within each biomarker ────────────────────────────────────
pc_y_offsets = {'PC1': +PC_OFFSET, 'PC2': 0, 'PC3': -PC_OFFSET}

for _, row in res_df.iterrows():
    bio   = row['biomarker']
    pc    = row['PC']
    yc    = bio_centers[bio] + pc_y_offsets[pc]
    beta  = row['beta']
    ci_lo = row['ci_lo']
    ci_hi = row['ci_hi']
    p     = row['p']
    col   = PC_COLORS[pc]
    fa, ea = sig_alpha(p)

    # CI line
    ax.plot([ci_lo, ci_hi], [yc, yc],
            color=col, lw=1.6, alpha=max(ea, 0.35),
            solid_capstyle='round', zorder=3)

    # Point
    if fa == 0:   # ns: open circle
        ax.plot(beta, yc, 'o', ms=6.5,
                mfc='white', mec=col, mew=1.2,
                alpha=ea, zorder=4)
    else:
        ax.plot(beta, yc, 'o', ms=6.5,
                mfc=col, mec=col, mew=0.6,
                alpha=fa, zorder=4)

# ── Biomarker labels (left side) ──────────────────────────────────────────
# Group header bold + R² inline, then PC sub-labels
for col, label in BIO_SPECS:
    yc = bio_centers[label]
    r2 = res_df[res_df['biomarker'] == label]['r2'].iloc[0]
    n  = res_df[res_df['biomarker'] == label]['n'].iloc[0]

    # Bold biomarker name + R²
    ax.text(-0.01, yc + PC_OFFSET + 0.16,
            f'{label}   (R² = {r2:.3f})',
            ha='right', va='center', transform=ax.get_yaxis_transform(),
            fontsize=9.5, fontweight='bold', color='#1A1A1A')

    # PC sub-labels
    for pc, dy in pc_y_offsets.items():
        ax.text(-0.01, yc + dy,
                pc,
                ha='right', va='center', transform=ax.get_yaxis_transform(),
                fontsize=8, color=PC_COLORS[pc], fontweight='bold')

# ── X axis ────────────────────────────────────────────────────────────────
ax.set_xlim(-0.32, 0.32)
ax.set_xticks([-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3])
ax.set_xlabel('Standardized β (± 95% CI)',
              fontsize=9.5, color='#333333', labelpad=6)

# ── Y axis ────────────────────────────────────────────────────────────────
ax.set_ylim(-BIO_GAP / 2 - 0.1,
             (N_BIO - 1) * BIO_GAP + BIO_GAP / 2 + 0.1)
ax.yaxis.set_visible(False)

# ── Spines ────────────────────────────────────────────────────────────────
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_color('#AAAAAA')
ax.tick_params(axis='x', colors='#666666')

# ── Legend ────────────────────────────────────────────────────────────────
# PC color legend (top section)
pc_handles = [
    Line2D([0],[0], color=PC_COLORS[pc], lw=2.0,
           marker='o', ms=5.5, mfc=PC_COLORS[pc], mec=PC_COLORS[pc],
           label=PC_LABELS[pc])
    for pc in PC_COLS
]
# Significance legend (bottom section)
sig_handles = [
    Line2D([0],[0], color='#555555', lw=1.5,
           marker='o', ms=6, mfc='#555555', mec='#555555', label='p < .01'),
    Line2D([0],[0], color='#555555', lw=1.5,
           marker='o', ms=6, mfc='#555555', mec='#555555', alpha=0.65, label='p < .05'),
    Line2D([0],[0], color='#555555', lw=1.5,
           marker='o', ms=6, mfc='#555555', mec='#555555', alpha=0.35, label='p < .10'),
    Line2D([0],[0], color='#888888', lw=1.2,
           marker='o', ms=6, mfc='white', mec='#888888', mew=1.2, label='ns'),
]

leg1 = ax.legend(handles=pc_handles, loc='lower right',
                 frameon=False, fontsize=8, title='Stress Dimension',
                 title_fontsize=8.2,
                 handlelength=1.6, labelspacing=0.5,
                 bbox_to_anchor=(1.0, 0.22))
leg1.get_title().set_fontweight('bold')
ax.add_artist(leg1)

leg2 = ax.legend(handles=sig_handles, loc='lower right',
                 frameon=False, fontsize=8, title='Significance',
                 title_fontsize=8.2,
                 handlelength=1.6, labelspacing=0.5,
                 bbox_to_anchor=(1.0, 0.0))
leg2.get_title().set_fontweight('bold')

# ── Caption note ──────────────────────────────────────────────────────────
fig.text(L, 0.025,
         'Each biomarker regressed simultaneously on PC1, PC2, and PC3. '
         'Coefficients standardized by biomarker SD.',
         ha='left', va='bottom', fontsize=7.5,
         color='#777777', fontstyle='italic',
         transform=fig.transFigure)

# ── Save ──────────────────────────────────────────────────────────────────
save_publication_figure(fig, f'{OUTDIR}/fig3_forest.png',
                        formats=['png', 'pdf'], dpi=300)
for ext in ['png', 'pdf']:
    shutil.copy(f'{OUTDIR}/fig3_forest.{ext}',
                f'{BIODIR}/Fig3_Forest.{ext}')
print('Saved fig3_forest')
