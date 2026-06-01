#!/usr/bin/env python3
"""
Figure 2 Scatterplots v2 — styled to match Claude Design panel B aesthetic.

Header style:   Bold "CV1" in phenotype color
                "DEPRIVATION PHENOTYPE" in small allcaps below
                Thin accent rule under subtitle (matches panel B)
Points:         Phenotype color fill, slightly darker edge, moderate alpha
Regression:     Solid phenotype-color line, no CI band
Zero refs:      Very light gray (#E8E8E8), 0.5pt
Axes:           Left + bottom only, light gray (#AAAAAA), 0.65pt
r annotation:   Top-left, bold, phenotype color
No outer box.
"""
import sys, numpy as np, pandas as pd, shutil
sys.path.insert(0, '/sessions/brave-charming-carson/mnt/outputs/sci_viz')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from figure_export import save_publication_figure

plt.rcParams.update({
    'font.family'      : 'sans-serif',
    'font.sans-serif'  : ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size'        : 9,
    'axes.labelsize'   : 9,
    'xtick.labelsize'  : 8,
    'ytick.labelsize'  : 8,
    'axes.linewidth'   : 0.65,
    'xtick.major.width': 0.65,
    'ytick.major.width': 0.65,
    'xtick.major.size' : 3.0,
    'ytick.major.size' : 3.0,
    'xtick.minor.visible': False,
    'ytick.minor.visible': False,
    'figure.constrained_layout.use': False,
    'axes.facecolor'   : 'white',
    'figure.facecolor' : 'white',
})

DATA   = '/sessions/brave-charming-carson/mnt/BioAgingComposite'
OUTDIR = '/sessions/brave-charming-carson/mnt/outputs'
BIODIR = DATA

# ── Phenotype colors ──────────────────────────────────────────────────────
CV1_COL   = '#1B6CA8'
CV2_COL   = '#A63228'

def lighten(hex_col, factor=0.45):
    """Mix color with white by factor (0=original, 1=white)."""
    rgb = np.array(mcolors.to_rgb(hex_col))
    return tuple(rgb + (1 - rgb) * factor)

# ── CCA (SVD-based structure coefficients) ────────────────────────────────
def full_cca(X_raw, Y_raw):
    Xz = (X_raw - X_raw.mean(0)) / (X_raw.std(0) + 1e-10)
    Yz = (Y_raw - Y_raw.mean(0)) / (Y_raw.std(0) + 1e-10)
    N  = Xz.shape[0]
    U, D, Vt = np.linalg.svd(Xz.T @ Yz / (N - 1), full_matrices=False)
    n_cv = min(X_raw.shape[1], Y_raw.shape[1])
    D, U, V = D[:n_cv], U[:, :n_cv], Vt.T[:, :n_cv]
    Xs, Ys = Xz @ U, Yz @ V
    def struct_coef(A, B):
        out = np.zeros((A.shape[1], B.shape[1]))
        for i in range(A.shape[1]):
            for j in range(B.shape[1]):
                m = ~(np.isnan(A[:, i]) | np.isnan(B[:, j]))
                if m.sum() > 5:
                    a, b = A[m, i], B[m, j]
                    a = (a - a.mean()) / (a.std() + 1e-10)
                    b = (b - b.mean()) / (b.std() + 1e-10)
                    out[i, j] = (a * b).mean()
        return out
    return {'D': D, 'Xs': Xs, 'Ys': Ys,
            'Xl': struct_coef(X_raw, Xs), 'Yl': struct_coef(Y_raw, Ys)}

# ── Load + run CCA ────────────────────────────────────────────────────────
df = (pd.read_csv(f'{DATA}/intercepts_final.csv')
        .merge(pd.read_csv(f'{DATA}/stress_pcs_final.csv'), on='SubID'))

BIO = ['t1_mtdna', 't1_telo', 't1_cort_AUC', 't1_BMI', 't1_Tanner', 't1_BrainAgeGap_Resid']
PC  = ['PC1', 'PC2', 'PC3']

mask = df[PC + BIO].notna().all(axis=1)
X    = df.loc[mask, PC].values
Y    = df.loc[mask, BIO].values
N    = mask.sum()
print(f'N = {N}')

res = full_cca(X, Y)

# Sign correction
for cv_idx, check_x_idx in [(0, 1), (1, 0)]:
    if res['Xl'][check_x_idx, cv_idx] < 0:
        res['Xs'][:, cv_idx] *= -1
        res['Ys'][:, cv_idx] *= -1
        res['Xl'][:, cv_idx] *= -1
        res['Yl'][:, cv_idx] *= -1

print(f"CV1 r={res['D'][0]:.3f}  PC2={res['Xl'][1,0]:.3f} (should be +)")
print(f"CV2 r={res['D'][1]:.3f}  PC1={res['Xl'][0,1]:.3f} (should be +)")


# ── Draw function ─────────────────────────────────────────────────────────
def draw_scatter(xs, ys, r_val, p_val, cv_label, pheno_label, col):

    FIG_W, FIG_H = 5.0, 3.8          # inches
    L, R, T, B   = 0.115, 0.97, 0.84, 0.14   # axes margins as fractions

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    plt.subplots_adjust(left=L, right=R, top=T, bottom=B)

    light = lighten(col, 0.45)
    dark  = col

    # ── Zero reference lines ───────────────────────────────────────────────
    ax.axhline(0, color='#E5E5E5', lw=0.6, zorder=1)
    ax.axvline(0, color='#E5E5E5', lw=0.6, zorder=1)

    # ── Points ────────────────────────────────────────────────────────────
    ax.scatter(xs, ys,
               s=18, facecolors=light, edgecolors=dark,
               linewidths=0.45, alpha=0.85, zorder=3)

    # ── Regression line ───────────────────────────────────────────────────
    m, b = np.polyfit(xs, ys, 1)
    xl = np.linspace(xs.min() - 0.4, xs.max() + 0.4, 400)
    ax.plot(xl, m * xl + b, color=dark, lw=1.8, zorder=4, solid_capstyle='round')

    # Clip regression line to data range with small padding
    pad = 0.25
    ax.set_xlim(xs.min() - pad, xs.max() + pad)
    ax.set_ylim(ys.min() - pad, ys.max() + pad)

    # ── r / p annotation — tightly stacked, white bg for legibility ──────
    p_str = 'p < .001' if p_val < 0.001 else f'p = {p_val:.3f}'
    wb = dict(facecolor='white', edgecolor='none', alpha=0.80, pad=1.2, boxstyle='square,pad=0.18')
    ax.text(0.04, 0.96,
            f'r = {r_val:.2f}',
            transform=ax.transAxes, fontsize=8.5,
            va='top', ha='left', color=dark, fontweight='bold', zorder=5,
            bbox=wb)
    ax.text(0.04, 0.905,
            p_str,
            transform=ax.transAxes, fontsize=7.5,
            va='top', ha='left', color='#777777', zorder=5,
            bbox=wb)

    # ── Axis labels ────────────────────────────────────────────────────────
    ax.set_xlabel('Stress Variate Score', fontsize=8.5, color='#333333', labelpad=4)
    ax.set_ylabel('Biomarker Variate Score', fontsize=8.5, color='#333333', labelpad=4)

    # ── Spine styling ─────────────────────────────────────────────────────
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#AAAAAA')
    ax.spines['bottom'].set_color('#AAAAAA')
    ax.tick_params(colors='#666666', which='both')

    # ── Panel header: bold CV label + allcaps subtitle + thin rule ─────────
    # These are placed in figure coordinates above the axes
    # CV label (e.g. "CV1") — bold, phenotype color
    fig.text(L, T + 0.045, cv_label,
             fontsize=10, fontweight='bold', color=col,
             ha='left', va='bottom', transform=fig.transFigure)
    # Subtitle (e.g. "DEPRIVATION PHENOTYPE") — small allcaps, gray
    fig.text(L, T + 0.010, pheno_label.upper(),
             fontsize=6.5, color='#888888', fontweight='normal',
             ha='left', va='bottom', transform=fig.transFigure,
             style='normal')
    # Thin accent rule under subtitle (matches panel B style)
    line_y = T + 0.005
    from matplotlib.lines import Line2D
    line = Line2D([L, R], [line_y, line_y],
                  transform=fig.transFigure, color=col,
                  linewidth=0.8, alpha=0.5, clip_on=False)
    fig.add_artist(line)

    return fig


# ── Render ────────────────────────────────────────────────────────────────
configs = [
    (0, 0.0030, 'CV1', 'Deprivation Phenotype', CV1_COL, 'fig2_scatter_v2_cv1', 'Fig2_Scatter_v2_CV1'),
    (1, 0.0020, 'CV2', 'Threat Phenotype',       CV2_COL, 'fig2_scatter_v2_cv2', 'Fig2_Scatter_v2_CV2'),
]

for cv_idx, p_val, cv_label, pheno_label, col, fname, bioname in configs:
    fig = draw_scatter(
        res['Xs'][:, cv_idx], res['Ys'][:, cv_idx],
        r_val=res['D'][cv_idx], p_val=p_val,
        cv_label=cv_label, pheno_label=pheno_label, col=col,
    )
    save_publication_figure(fig, f'{OUTDIR}/{fname}.png',
                            formats=['png', 'pdf'], dpi=300)
    for ext in ['png', 'pdf']:
        shutil.copy(f'{OUTDIR}/{fname}.{ext}', f'{BIODIR}/{bioname}.{ext}')
    print(f'Saved {fname}')
