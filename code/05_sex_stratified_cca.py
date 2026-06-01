#!/usr/bin/env python3
"""
Sex-stratified CCA: females (N=132) and males (N=93) separately.
Mirrors main analysis exactly (full_cca, 5000 perms, seed=42).
Sign convention: CV1 = deprivation-dominant (PC2 positive), CV2 = threat-dominant (PC1 positive).
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# ── full_cca() copied verbatim from final_mice_analysis.py ────────────────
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

def sign_correct(res):
    """Orient: CV1 = PC2 (deprivation) positive, CV2 = PC1 (threat) positive."""
    # PC indices: PC1=0, PC2=1, PC3=2
    for cv_idx, check_pc in [(0, 1), (1, 0)]:
        if res['X_loadings'][check_pc, cv_idx] < 0:
            res['X_scores'][:, cv_idx]  *= -1
            res['Y_scores'][:, cv_idx]  *= -1
            res['X_loadings'][:, cv_idx] *= -1
            res['Y_loadings'][:, cv_idx] *= -1
    return res

def print_results(label, res, bio_labels, pc_labels, n_cv=3):
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    for k in range(n_cv):
        r = res['canon_r'][k]
        p = res['perm_ps'][k]
        sig = '**' if p < .01 else ('*' if p < .05 else 'ns')
        print(f"\n  CV{k+1}: r = {r:.3f}, p = {p:.3f} {sig}")
        print(f"  Stress loadings:")
        for i, lab in enumerate(pc_labels):
            print(f"    {lab}: {res['X_loadings'][i,k]:+.3f}")
        print(f"  Biomarker loadings:")
        for i, lab in enumerate(bio_labels):
            print(f"    {lab}: {res['Y_loadings'][i,k]:+.3f}")

# ── Load data ─────────────────────────────────────────────────────────────
bio    = pd.read_csv(f'{DATA}/intercepts_final.csv')
slopes = pd.read_csv(f'{DATA}/slopes_final.csv')
pcs    = pd.read_csv(f'{DATA}/stress_pcs_final.csv')
stress = pd.read_csv(f'{DATA}/stressors_mice_imputed_R.csv')[['SubID','demo_Sex.T1']]

df = bio.merge(slopes, on='SubID').merge(pcs, on='SubID').merge(stress, on='SubID')

BIO_INT = ['t1_mtdna','t1_telo','t1_cort_AUC','t1_BMI','t1_Tanner','t1_BrainAgeGap_Resid']
BIO_SLP = ['slope_mtdna','slope_telo','slope_cort_AUC','slope_BMI','slope_Tanner','slope_BrainAgeGap_Resid']
PC      = ['PC1','PC2','PC3']

BIO_LABELS = ['mtDNA CN','Telomere Length','Cortisol AUC','BMI','Pubertal Stage','Brain Age Gap']
PC_LABELS  = ['Cumulative Stress & Trauma (PC1)',
              'Low Parental Support (PC2)',
              'Neighborhood Disadvantage (PC3)']

females = df[df['demo_Sex.T1'] == 2.0].copy()
males   = df[df['demo_Sex.T1'] == 1.0].copy()

print(f"Females N = {len(females)}, Males N = {len(males)}")

# ── Intercepts CCA ────────────────────────────────────────────────────────
for label, sub in [('FEMALES — Intercepts CCA', females),
                   ('MALES   — Intercepts CCA', males)]:
    mask = sub[PC + BIO_INT].notna().all(axis=1)
    print(f"\n{label}: listwise N = {mask.sum()}")
    X = sub.loc[mask, PC].values
    Y = sub.loc[mask, BIO_INT].values
    print(f"Running {label} (5000 perms)...")
    res = full_cca(X, Y, PC_LABELS, BIO_LABELS, n_perm=5000, seed=42)
    res = sign_correct(res)
    print_results(label, res, BIO_LABELS, PC_LABELS)

    # Save scores
    scores = sub.loc[mask, ['SubID']].copy().reset_index(drop=True)
    for k in range(3):
        scores[f'stress_cv{k+1}'] = res['X_scores'][:, k]
        scores[f'bio_cv{k+1}']    = res['Y_scores'][:, k]
    sex_str = 'female' if '2.0' in label or 'FEMALE' in label else 'male'
    scores.to_csv(f'{DATA}/sex_strat_scores_{sex_str}.csv', index=False)
    print(f"Scores saved: sex_strat_scores_{sex_str}.csv")

# ── Slopes CCA ────────────────────────────────────────────────────────────
print("\n\n=== SLOPES CCA (p-values only) ===")
for label, sub in [('Females', females), ('Males', males)]:
    mask = sub[PC + BIO_SLP].notna().all(axis=1)
    X = sub.loc[mask, PC].values
    Y = sub.loc[mask, BIO_SLP].values
    print(f"\nRunning {label} slopes CCA (N={mask.sum()}, 5000 perms)...")
    res = full_cca(X, Y, PC_LABELS, BIO_LABELS, n_perm=5000, seed=42)
    for k in range(3):
        print(f"  {label} CV{k+1}: r = {res['canon_r'][k]:.3f}, p = {res['perm_ps'][k]:.3f}")
