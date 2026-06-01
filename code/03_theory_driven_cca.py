#!/usr/bin/env python3
"""
Theory-driven CCA: threat vs. deprivation composites
Mirrors the full_cca() approach from final_mice_analysis.py
"""

import sys
import numpy as np
import pandas as pd

# ── full_cca() copied verbatim from final_mice_analysis.py ────────────────
def full_cca(X_raw, Y_raw, labels_x, labels_y, n_perm=5000, seed=42):
    """Full CCA decomposition with permutation testing."""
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
            'X_scores': Xs, 'Y_scores': Ys,
            'labels_x': labels_x, 'labels_y': labels_y}

DATA = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# ── Variable assignments ───────────────────────────────────────────────────
THREAT_VARS = [
    'TESI_obj_sumsev.T1',
    'TESI_sub_sumsev.T1',
    'TESI_Threat_T1',
    'TESI_Unpredictability_T1',
    'ELSQ_T1',
    'PCS_Child_2_T1_T2',
    'PPC_Control_T1_T2',
    'ASR_Tot_Probs_Total',
]

DEPRIVATION_VARS = [
    'MNBS_Total_T1_T2',
    'PAQ_child_T1_T2',
    'PMC_Tot_rev_T1_T2',
    'PPC_Warmth_T1_T2',
    'MSPSS_Total_T1_T2',
    'CES_PollutionBurdenScore.4',
    'CES_Pop.Char.Score.4',
    'ADI_NATRANK',
]

BIO_INT = ['t1_mtdna', 't1_telo', 't1_cort_AUC', 't1_BMI', 't1_Tanner', 't1_BrainAgeGap_Resid']
BIO_SLP = ['slope_mtdna', 'slope_telo', 'slope_cort_AUC', 'slope_BMI', 'slope_Tanner', 'slope_BrainAgeGap_Resid']

BIO_LABELS = ['mtDNA CN', 'Telomere Length', 'Cortisol AUC', 'BMI', 'Pubertal Stage', 'Brain Age Gap']

# ── Load data ──────────────────────────────────────────────────────────────
stress_raw = pd.read_csv(f'{DATA}/stressors_mice_imputed_R.csv')
intercepts = pd.read_csv(f'{DATA}/intercepts_final.csv')
slopes     = pd.read_csv(f'{DATA}/slopes_final.csv')

df = intercepts.merge(slopes, on='SubID').merge(stress_raw[['SubID'] + THREAT_VARS + DEPRIVATION_VARS], on='SubID')

print(f"Merged N = {len(df)}")

# ── Build composites ───────────────────────────────────────────────────────
# Z-score each variable, then average within category
def make_composite(df, varlist):
    zscored = df[varlist].apply(lambda col: (col - col.mean()) / col.std())
    return zscored.mean(axis=1)

df['threat_composite']     = make_composite(df, THREAT_VARS)
df['deprivation_composite'] = make_composite(df, DEPRIVATION_VARS)

r_composites = df[['threat_composite', 'deprivation_composite']].corr().iloc[0, 1]
print(f"\nInter-composite correlation (threat vs. deprivation): r = {r_composites:.3f}")

# ── Intercepts CCA ─────────────────────────────────────────────────────────
STRESS_COLS = ['threat_composite', 'deprivation_composite']
mask_int = df[STRESS_COLS + BIO_INT].notna().all(axis=1)
print(f"\nIntercepts model N (listwise): {mask_int.sum()}")

X_int = df.loc[mask_int, STRESS_COLS].values
Y_int = df.loc[mask_int, BIO_INT].values

print("Running intercepts CCA (5000 permutations)...")
cca_int = full_cca(X_int, Y_int,
                   labels_x=['Threat', 'Deprivation'],
                   labels_y=BIO_LABELS,
                   n_perm=5000, seed=42)

# Sign convention: CV1 = deprivation-dominant (flip if threat loading > deprivation loading on CV1)
# Deprivation is index 1 in STRESS_COLS
for cv_idx in range(2):
    # For CV1 (idx=0): want deprivation loading (row 1) to be positive
    # For CV2 (idx=1): want threat loading (row 0) to be positive
    check_row = 1 if cv_idx == 0 else 0
    if cca_int['X_loadings'][check_row, cv_idx] < 0:
        cca_int['X_scores'][:, cv_idx]  *= -1
        cca_int['Y_scores'][:, cv_idx]  *= -1
        cca_int['X_loadings'][:, cv_idx] *= -1
        cca_int['Y_loadings'][:, cv_idx] *= -1

print("\n=== INTERCEPTS CCA RESULTS ===")
for k in range(2):
    r = cca_int['canon_r'][k]
    p = cca_int['perm_ps'][k]
    p_str = f"p = {p:.3f}" if p >= 0.001 else "p < .001"
    print(f"\nCV{k+1}: r = {r:.3f}, {p_str}")
    print(f"  Stress loadings:")
    for i, lab in enumerate(['Threat', 'Deprivation']):
        print(f"    {lab}: {cca_int['X_loadings'][i, k]:+.3f}")
    print(f"  Biomarker loadings:")
    for i, lab in enumerate(BIO_LABELS):
        print(f"    {lab}: {cca_int['Y_loadings'][i, k]:+.3f}")

# ── Slopes CCA ────────────────────────────────────────────────────────────
mask_slp = df[STRESS_COLS + BIO_SLP].notna().all(axis=1)
print(f"\nSlopes model N (listwise): {mask_slp.sum()}")

X_slp = df.loc[mask_slp, STRESS_COLS].values
Y_slp = df.loc[mask_slp, BIO_SLP].values

print("Running slopes CCA (5000 permutations)...")
cca_slp = full_cca(X_slp, Y_slp,
                   labels_x=['Threat', 'Deprivation'],
                   labels_y=BIO_LABELS,
                   n_perm=5000, seed=42)

print("\n=== SLOPES CCA RESULTS ===")
for k in range(2):
    r = cca_slp['canon_r'][k]
    p = cca_slp['perm_ps'][k]
    p_str = f"p = {p:.3f}" if p >= 0.001 else "p < .001"
    print(f"CV{k+1}: r = {r:.3f}, {p_str}")

# ── Save scores for psychopathology follow-up ─────────────────────────────
scores_df = df.loc[mask_int, ['SubID']].copy()
scores_df['stress_cv1_td'] = cca_int['X_scores'][:, 0]
scores_df['bio_cv1_td']    = cca_int['Y_scores'][:, 0]
scores_df['stress_cv2_td'] = cca_int['X_scores'][:, 1]
scores_df['bio_cv2_td']    = cca_int['Y_scores'][:, 1]
scores_df.to_csv(f'{DATA}/td_cca_scores.csv', index=False)
print(f"\nCV scores saved to td_cca_scores.csv (N={len(scores_df)})")
