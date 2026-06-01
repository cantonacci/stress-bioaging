#!/usr/bin/env python3
"""
Sensitivity CCA: replace BrainAgeGap_Resid with cortical thickness (CT) and
total surface area (SA) from ENIGMA files.

Steps:
  1. Load T1 ENIGMA thickness + SA files
  2. Compute mean CT = mean(LThickness, RThickness)
         total SA = LSurfArea + RSurfArea
  3. Age-residualize CT and SA (same approach as BAG: resid ~ age, OLS)
  4. Bivariate correlations: CT↔BAG, SA↔BAG, CT↔SA
  5. Sensitivity CCA: 7 biomarkers (drop BAG, add CT_resid + SA_resid)
     Same full_cca() procedure: 5000 perms, seed=42
"""

import numpy as np
import pandas as pd
from scipy import stats

FS_BASE = '/sessions/brave-charming-carson/mnt/DevelopmentalBrainAgeModel'
BIO_BASE = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# ── full_cca() copied verbatim ────────────────────────────────────────────
def full_cca(X_raw, Y_raw, labels_x, labels_y, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    Xz = (X_raw - X_raw.mean(0)) / (X_raw.std(0) + 1e-10)
    Yz = (Y_raw - Y_raw.mean(0)) / (Y_raw.std(0) + 1e-10)
    N = Xz.shape[0]
    Sxy = Xz.T @ Yz / (N - 1)
    U, D, Vt = np.linalg.svd(Sxy, full_matrices=False)
    n_cv = min(X_raw.shape[1], Y_raw.shape[1])
    D = D[:n_cv]; U = U[:, :n_cv]; V = Vt.T[:, :n_cv]
    Xs = Xz @ U; Ys = Yz @ V

    def corr_mat(A, B):
        out = np.zeros((A.shape[1], B.shape[1]))
        for i in range(A.shape[1]):
            for j in range(B.shape[1]):
                mask = ~(np.isnan(A[:,i]) | np.isnan(B[:,j]))
                if mask.sum() > 5:
                    az = A[mask,i]; bz = B[mask,j]
                    az = (az-az.mean())/(az.std()+1e-10)
                    bz = (bz-bz.mean())/(bz.std()+1e-10)
                    out[i,j] = (az*bz).mean()
        return out

    Xl = corr_mat(X_raw, Xs); Yl = corr_mat(Y_raw, Ys)
    perm_ps = []
    for k in range(n_cv):
        obs = D[k]; count = 0
        for _ in range(n_perm):
            Yp = rng.permutation(Yz, axis=0)
            _, Dp, _ = np.linalg.svd(Xz.T @ Yp / (N-1), full_matrices=False)
            if k < len(Dp) and Dp[k] >= obs:
                count += 1
        perm_ps.append(max(count/n_perm, 1/n_perm))
    return {'canon_r': D, 'perm_ps': np.array(perm_ps),
            'X_loadings': Xl, 'Y_loadings': Yl,
            'X_scores': Xs, 'Y_scores': Ys}

def age_residualize(values, ages):
    """OLS residuals: values ~ age. Returns residuals (NaN where missing)."""
    mask = ~(np.isnan(values) | np.isnan(ages))
    resid = np.full(len(values), np.nan)
    if mask.sum() < 5:
        return resid
    X = np.column_stack([np.ones(mask.sum()), ages[mask]])
    y = values[mask]
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid[mask] = y - X @ beta
    return resid

def parse_subid(s):
    """Convert 'sub-001' -> 1, handling edge cases."""
    try:
        return int(str(s).replace('sub-', '').lstrip('0') or '0')
    except:
        return None

# ── 1. Load ENIGMA files ──────────────────────────────────────────────────
thick = pd.read_csv(f'{FS_BASE}/T1_CorticalMeasuresENIGMA_ThickAvg.csv')
surf  = pd.read_csv(f'{FS_BASE}/T1_CorticalMeasuresENIGMA_SurfAvg.csv')

thick['SubID'] = thick['SubjID'].apply(parse_subid)
surf['SubID']  = surf['SubjID'].apply(parse_subid)

# Drop any non-numeric SubIDs (sub-999 etc.)
thick = thick[thick['SubID'].notna() & (thick['SubID'] > 0)].copy()
surf  = surf[surf['SubID'].notna()  & (surf['SubID']  > 0)].copy()

# ── 2. Compute mean CT and total SA ──────────────────────────────────────
thick['mean_CT'] = (thick['LThickness'] + thick['RThickness']) / 2
surf['total_SA'] = surf['LSurfArea'] + surf['RSurfArea']

fs_df = thick[['SubID','mean_CT']].merge(surf[['SubID','total_SA']], on='SubID')
print(f"ENIGMA T1 N (CT+SA): {len(fs_df)}")

# ── 3. Merge with biomarkers + age ────────────────────────────────────────
bio   = pd.read_csv(f'{BIO_BASE}/intercepts_final.csv')
pcs   = pd.read_csv(f'{BIO_BASE}/stress_pcs_final.csv')
ages  = pd.read_csv(f'{BIO_BASE}/biomarkers_mice_imputed_R.csv')[['SubID','t1_age']]

df = bio.merge(pcs, on='SubID').merge(ages, on='SubID').merge(fs_df, on='SubID', how='left')
print(f"Merged analytic sample N: {len(df)}")
print(f"N with CT data: {df['mean_CT'].notna().sum()}")
print(f"N with SA data: {df['total_SA'].notna().sum()}")

# ── 4. Age-residualize CT and SA ─────────────────────────────────────────
df['CT_resid'] = age_residualize(df['mean_CT'].values, df['t1_age'].values)
df['SA_resid'] = age_residualize(df['total_SA'].values, df['t1_age'].values)

print(f"\nAge residualization complete.")
print(f"N with CT_resid: {df['CT_resid'].notna().sum()}")
print(f"N with SA_resid: {df['SA_resid'].notna().sum()}")

# ── 5. Bivariate correlations with BAG ───────────────────────────────────
print("\n=== BIVARIATE CORRELATIONS ===")
pairs = [
    ('CT_resid',              't1_BrainAgeGap_Resid', 'CT (resid) vs BAG'),
    ('SA_resid',              't1_BrainAgeGap_Resid', 'SA (resid) vs BAG'),
    ('CT_resid',              'SA_resid',              'CT (resid) vs SA (resid)'),
    ('mean_CT',               'total_SA',              'CT (raw)   vs SA (raw)'),
]
for col_a, col_b, label in pairs:
    if col_a in df.columns and col_b in df.columns:
        mask = df[[col_a, col_b]].notna().all(axis=1)
        r, p = stats.pearsonr(df.loc[mask, col_a], df.loc[mask, col_b])
        print(f"  {label}: r = {r:+.3f}, p = {p:.4f}, N = {mask.sum()}")

# ── 6. Sensitivity CCA ───────────────────────────────────────────────────
BIO_SENS = ['t1_mtdna', 't1_telo', 't1_cort_AUC', 't1_BMI', 't1_Tanner',
            'CT_resid', 'SA_resid']
PC = ['PC1', 'PC2', 'PC3']

BIO_LABELS = ['mtDNA CN', 'Telomere Length', 'Cortisol AUC', 'BMI',
              'Pubertal Stage', 'Cortical Thickness', 'Surface Area']
PC_LABELS  = ['Cumulative Stress & Trauma (PC1)',
              'Low Parental Support (PC2)',
              'Neighborhood Disadvantage (PC3)']

mask = df[PC + BIO_SENS].notna().all(axis=1)
print(f"\nSensitivity CCA listwise N = {mask.sum()}")
X = df.loc[mask, PC].values
Y = df.loc[mask, BIO_SENS].values

print("Running sensitivity CCA (5000 perms)...")
res = full_cca(X, Y, PC_LABELS, BIO_LABELS, n_perm=5000, seed=42)

n_cv = 3
print(f"\n{'='*60}")
print("SENSITIVITY CCA: CT + SA replacing BAG")
print(f"{'='*60}")
for k in range(n_cv):
    r = res['canon_r'][k]
    p = res['perm_ps'][k]
    sig = '***' if p < .001 else ('**' if p < .01 else ('*' if p < .05 else 'ns'))
    print(f"\n  CV{k+1}: r = {r:.3f}, p = {p:.3f} {sig}")
    print(f"  Stress loadings:")
    for i, lab in enumerate(PC_LABELS):
        print(f"    {lab}: {res['X_loadings'][i,k]:+.3f}")
    print(f"  Biomarker loadings:")
    for i, lab in enumerate(BIO_LABELS):
        print(f"    {lab}: {res['Y_loadings'][i,k]:+.3f}")

# Save scores
scores = df.loc[mask, ['SubID']].copy().reset_index(drop=True)
for k in range(n_cv):
    scores[f'stress_cv{k+1}'] = res['X_scores'][:, k]
    scores[f'bio_cv{k+1}']    = res['Y_scores'][:, k]
scores.to_csv(f'{BIO_BASE}/structural_sensitivity_scores.csv', index=False)
print("\nScores saved: structural_sensitivity_scores.csv")
