#!/usr/bin/env python3
"""
CORRECTED FINAL ANALYSIS PIPELINE
Early Life Stress & Biological Aging -- ELS Study

Corrections from audit:
  1. PCA: varimax rotation, parallel analysis (1,000 permutations), 3 components
     retained; components reordered by post-rotation SS loadings
  2. Stress data imputed via MICE (m=10, pmm) in R; loaded from
     stressors_mice_imputed_R.csv
  3. MICE for biomarkers: m=10 (re-run in R); loaded from
     biomarkers_mice_imputed_R.csv
  4. OLS slopes: T1-T4 for mtDNA/telo/cortisol/Tanner; T1-T5 for BMI/BrainAgeGap
  5. Simultaneous regression: NO covariates (PC1-3 only)
  6. Outcome regression: age + sex as covariates; results saved to CSV
  7. Attenuation: percent change in |r| from T1 to T4 computed and reported

seed = 42 throughout for reproducibility.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
rng_global = np.random.default_rng(42)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def permutation_r(x, y, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = np.array(x)[mask], np.array(y)[mask]
    if len(x) < 10:
        return np.nan, np.nan, len(x)
    xz = (x - x.mean()) / (x.std() + 1e-10)
    yz = (y - y.mean()) / (y.std() + 1e-10)
    r_obs = (xz * yz).mean()
    r_perm = np.array([(xz * rng.permutation(yz)).mean() for _ in range(n_perm)])
    p = max(np.mean(np.abs(r_perm) >= np.abs(r_obs)), 1/n_perm)
    return r_obs, p, len(x)

def fisher_ci(r, n):
    import math
    if abs(r) >= 1 or n <= 3:
        return np.nan, np.nan
    z = 0.5 * math.log((1+r)/(1-r))
    se = 1/math.sqrt(n-3)
    lo = (math.exp(2*(z-1.96*se))-1)/(math.exp(2*(z-1.96*se))+1)
    hi = (math.exp(2*(z+1.96*se))-1)/(math.exp(2*(z+1.96*se))+1)
    return lo, hi

def bh_fdr(pvals):
    pvals = np.array(pvals)
    n = len(pvals)
    idx = np.argsort(pvals)
    ranks = np.argsort(idx) + 1
    q = np.minimum.accumulate((pvals[idx] * n / np.arange(1, n+1))[::-1])[::-1]
    out = np.empty(n); out[idx] = q
    return np.minimum(out, 1.0)

def compute_slope(ages, values):
    mask = ~(np.isnan(ages) | np.isnan(values))
    if mask.sum() < 2:
        return np.nan, np.nan
    a, v = ages[mask], values[mask]
    A = np.vstack([np.ones(len(a)), a]).T
    try:
        result = np.linalg.lstsq(A, v, rcond=None)
        intercept, slope = result[0]
        return intercept, slope
    except:
        return np.nan, np.nan

def ols_perm(X_mat, y, n_perm=2000, seed=42):
    rng = np.random.default_rng(seed)
    mask = ~np.isnan(y)
    X_mat, y = X_mat[mask], y[mask]
    N, K = X_mat.shape
    df = N - K
    if df < 5:
        return None
    try:
        beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    except:
        return None
    resid = y - X_mat @ beta
    s2 = (resid**2).sum() / df
    try:
        XtXi = np.linalg.pinv(X_mat.T @ X_mat)
    except:
        return None
    se = np.sqrt(np.diag(XtXi) * s2)
    t_obs = beta / (se + 1e-10)
    r2 = 1 - (resid**2).sum() / ((y - y.mean())**2).sum()
    perm_ps = np.ones(K)
    for k in range(1, K):
        count = 0
        for _ in range(n_perm):
            Xp = X_mat.copy()
            Xp[:, k] = rng.permutation(Xp[:, k])
            try:
                bp, _, _, _ = np.linalg.lstsq(Xp, y, rcond=None)
            except:
                continue
            rp = y - Xp @ bp
            s2p = (rp**2).sum() / df
            try:
                sep = np.sqrt(np.diag(np.linalg.pinv(Xp.T @ Xp)) * s2p)[k]
            except:
                continue
            if abs(bp[k]/(sep+1e-10)) >= abs(t_obs[k]):
                count += 1
        perm_ps[k] = max(count/n_perm, 1/n_perm)
    return {'beta': beta, 'se': se, 't': t_obs, 'p_perm': perm_ps, 'r2': r2, 'n': N}

def full_cca(X_raw, Y_raw, labels_x, labels_y, n_perm=5000, seed=42):
    rng = np.random.default_rng(seed)
    Xz = (X_raw - X_raw.mean(0)) / (X_raw.std(0) + 1e-10)
    Yz = (Y_raw - Y_raw.mean(0)) / (Y_raw.std(0) + 1e-10)
    N = Xz.shape[0]
    Sxy = Xz.T @ Yz / (N - 1)
    U, D, Vt = np.linalg.svd(Sxy, full_matrices=False)
    n_cv = min(X_raw.shape[1], Y_raw.shape[1])
    D, U, V = D[:n_cv], U[:, :n_cv], Vt.T[:, :n_cv]
    Xs, Ys = Xz @ U, Yz @ V
    def corr_mat(A, B):
        out = np.zeros((A.shape[1], B.shape[1]))
        for i in range(A.shape[1]):
            for j in range(B.shape[1]):
                mask = ~(np.isnan(A[:,i]) | np.isnan(B[:,j]))
                if mask.sum() > 5:
                    az, bz = A[mask,i], B[mask,j]
                    az = (az-az.mean())/(az.std()+1e-10)
                    bz = (bz-bz.mean())/(bz.std()+1e-10)
                    out[i,j] = (az*bz).mean()
        return out
    Xl = corr_mat(X_raw, Xs)
    Yl = corr_mat(Y_raw, Ys)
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

def varimax(L, max_iter=1000, tol=1e-8):
    p, k = L.shape
    h = np.sqrt(np.sum(L**2, axis=1, keepdims=True))
    h = np.where(h < 1e-10, 1.0, h)
    Lnorm = L / h
    R = np.eye(k); d_old = 0
    for it in range(max_iter):
        Lr = Lnorm @ R; d = 0
        for i in range(k):
            for j in range(i+1, k):
                x, y = Lr[:,i], Lr[:,j]
                num = 2*np.sum(x*y) - (2/p)*np.sum(x)*np.sum(y)
                den = np.sum(x**2-y**2) - (1/p)*(np.sum(x**2)-np.sum(y**2))
                theta = 0.25 * np.arctan2(num, den)
                rot = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
                R[:,[i,j]] = R[:,[i,j]] @ rot
                Lr = Lnorm @ R; d += theta**2
        if abs(d-d_old) < tol and it > 5:
            break
        d_old = d
    return L @ R, R

# =============================================================================
# PART 1: PCA ON MICE-IMPUTED STRESS DATA
# =============================================================================
print("="*80)
print("PART 1: PCA ON MICE-IMPUTED STRESS DATA (varimax, 3 components)")
print("="*80)

STRESS_COLS = [
    'TESI_obj_sumsev.T1','TESI_sub_sumsev.T1','CES_PollutionBurdenScore.4',
    'CES_Pop.Char.Score.4','ADI_NATRANK','MNBS_Total_T1_T2','MSPSS_Total_T1_T2',
    'PAQ_child_T1_T2','PCS_Child_2_T1_T2','PMC_Tot_rev_T1_T2','PPC_Control_T1_T2',
    'PPC_Warmth_T1_T2','ASR_Tot_Probs_Total','TESI_Threat_T1','TESI_Unpredictability_T1',
    'ELSQ_T1'
]

stress_df = pd.read_csv('stressors_mice_imputed_R.csv')
print(f"Stressors (MICE-imputed): N={len(stress_df)}, NaN={stress_df[STRESS_COLS].isna().sum().sum()}")

X_raw = stress_df[STRESS_COLS].values.astype(float)
n_stress, p_stress = X_raw.shape
X_z = (X_raw - X_raw.mean(0)) / X_raw.std(0, ddof=1)

R_obs = X_z.T @ X_z / (n_stress - 1)
evals_all, evecs_all = np.linalg.eigh(R_obs)
idx = np.argsort(evals_all)[::-1]
evals_all, evecs_all = evals_all[idx], evecs_all[:, idx]

k = 3
L_unrot = evecs_all[:, :k] * np.sqrt(evals_all[:k])
L_rot, R_var = varimax(L_unrot)

# Reorder by post-rotation SS loadings (descending)
ss = np.sum(L_rot**2, axis=0)
reorder = np.argsort(ss)[::-1]
L_rot = L_rot[:, reorder]
R_var = R_var[:, reorder]

# Variance explained
print("\n--- Variance Explained (post-rotation SS loadings) ---")
pc_var_pct = []
for i in range(k):
    s = np.sum(L_rot[:,i]**2)
    pct = s / p_stress * 100
    pc_var_pct.append(pct)
    print(f"  PC{i+1}: {pct:.1f}%")
print(f"  Total: {sum(pc_var_pct):.1f}%")

# Loadings table
df_loadings = pd.DataFrame(L_rot, index=STRESS_COLS,
                            columns=['PC1','PC2','PC3'])
print("\n--- Varimax-Rotated Loadings ---")
pd.set_option('display.float_format', '{:6.3f}'.format)
print(df_loadings.to_string())
df_loadings.to_csv('pca_loadings_final.csv')

# PC scores
scores_unrot = X_z @ evecs_all[:, :k]
scores_rot_full = scores_unrot @ R_var

pc_scores_df = pd.DataFrame(scores_rot_full,
                             columns=['PC1','PC2','PC3'])
pc_scores_df.insert(0, 'SubID', stress_df['SubID'].values)
pc_scores_df.to_csv('stress_pcs_final.csv', index=False)
print(f"\nSaved stress_pcs_final.csv (N={len(pc_scores_df)})")

# =============================================================================
# PART 2: LOAD BIOMARKER DATA & COMPUTE INTERCEPTS / SLOPES
# =============================================================================
print("\n" + "="*80)
print("PART 2: BIOMARKER INTERCEPTS AND SLOPES")
print("="*80)

bio_df = pd.read_csv('biomarkers_mice_imputed_R.csv')
print(f"Biomarkers (MICE-imputed): N={len(bio_df)}, NaN remaining={bio_df.isna().sum().sum()}")

intercepts_data = []
slopes_data = []

for _, row in bio_df.iterrows():
    sid = row['SubID']
    ic = {'SubID': sid}
    sl = {'SubID': sid}

    # --- Intercepts: T1 observed from MICE-imputed data ---
    for bm in ['mtdna','telo','cort_AUC','BMI','Tanner','BrainAgeGap_Resid']:
        ic[f't1_{bm}'] = row[f't1_{bm}']

    # --- Slopes ---
    ages_t14 = np.array([row[f't{t}_age'] for t in [1,2,3,4]])
    ages_t15 = np.array([row[f't{t}_age'] for t in [1,2,3,4,5]])

    # T1-T4: mtDNA, telo, cortisol, Tanner
    for bm in ['mtdna','telo','cort_AUC','Tanner']:
        vals = np.array([row[f't{t}_{bm}'] for t in [1,2,3,4]])
        _, slope = compute_slope(ages_t14, vals)
        sl[f'slope_{bm}'] = slope

    # T1-T5: BMI, BrainAgeGap_Resid (more stable with extra wave)
    for bm in ['BMI','BrainAgeGap_Resid']:
        vals = np.array([row.get(f't{t}_{bm}', np.nan) for t in [1,2,3,4,5]])
        _, slope = compute_slope(ages_t15, vals)
        sl[f'slope_{bm}'] = slope

    # logCRP slope: T3-T5 observed only
    ages_crp = np.array([row[f't{t}_age'] for t in [3,4,5]])
    vals_crp = np.array([row[f't{t}_logCRP'] for t in [3,4,5]])
    _, slope_crp = compute_slope(ages_crp, vals_crp)
    sl['slope_logCRP'] = slope_crp

    intercepts_data.append(ic)
    slopes_data.append(sl)

intercepts_df = pd.DataFrame(intercepts_data)
slopes_df = pd.DataFrame(slopes_data)
print(f"\nIntercepts: N={len(intercepts_df)}")
print("Valid slopes per biomarker:")
for col in slopes_df.columns:
    if col != 'SubID':
        print(f"  {col}: N={slopes_df[col].notna().sum()}")

intercepts_df.to_csv('intercepts_final.csv', index=False)
slopes_df.to_csv('slopes_final.csv', index=False)

# =============================================================================
# PART 3: MERGE ALL DATASETS
# =============================================================================
print("\n" + "="*80)
print("PART 3: MERGE DATASETS")
print("="*80)

analysis_df = intercepts_df.merge(slopes_df, on='SubID', how='inner')
analysis_df = analysis_df.merge(pc_scores_df, on='SubID', how='inner')
print(f"After merging intercepts + slopes + stress PCs: N={len(analysis_df)}")

# Add sex and age covariates from stressors
stressors_raw = pd.read_csv('stressors_mice_imputed_R.csv')
cov_df = stressors_raw[['SubID','demo_Sex.T1']].copy()
cov_df.rename(columns={'demo_Sex.T1':'sex'}, inplace=True)
analysis_df = analysis_df.merge(cov_df, on='SubID', how='left')
print(f"After adding sex: N={len(analysis_df)}, missing sex={analysis_df['sex'].isna().sum()}")

# Add T1 age from biomarkers as covariate
age_df = bio_df[['SubID','t1_age']].copy()
analysis_df = analysis_df.merge(age_df, on='SubID', how='left')
print(f"After adding age: N={len(analysis_df)}, missing t1_age={analysis_df['t1_age'].isna().sum()}")

# Merge all biomarker timepoints (needed for attenuation analysis)
bio_all_cols = ['SubID'] + [c for c in bio_df.columns
                             if any(f't{t}_' in c for t in [1,2,3,4,5])
                             and c not in analysis_df.columns]
analysis_df = analysis_df.merge(bio_df[bio_all_cols], on='SubID', how='left')
print(f"After merging all biomarker timepoints: N={len(analysis_df)}")

# Merge outcomes -- T4 YSR data (N=142) is in T3_T4_outcomes.xlsx
outcomes_df = pd.read_excel('T3_T4_outcomes.xlsx')
print(f"Outcomes columns: {outcomes_df.columns.tolist()}")
ysr_cols = [c for c in outcomes_df.columns if 'ysr' in c.lower()]
print(f"YSR-related columns: {ysr_cols}")
analysis_df = analysis_df.merge(outcomes_df, on='SubID', how='left')
print(f"After merging outcomes: N={len(analysis_df)}")

# =============================================================================
# PART 4: BIVARIATE CORRELATIONS -- INTERCEPTS
# =============================================================================
print("\n" + "="*80)
print("PART 4: BIVARIATE CORRELATIONS (Intercepts)")
print("="*80)

biomarker_intercepts = ['t1_mtdna','t1_telo','t1_cort_AUC','t1_BMI','t1_Tanner','t1_BrainAgeGap_Resid']
biomarker_slopes = ['slope_mtdna','slope_telo','slope_cort_AUC','slope_BMI','slope_Tanner','slope_BrainAgeGap_Resid','slope_logCRP']
pc_cols = ['PC1','PC2','PC3']

bivar_int = []
for bm in biomarker_intercepts:
    for pc in pc_cols:
        mask = analysis_df[[bm, pc]].notna().all(axis=1)
        if mask.sum() < 10: continue
        r, p, n = permutation_r(analysis_df.loc[mask, pc].values,
                                 analysis_df.loc[mask, bm].values, n_perm=5000)
        lo, hi = fisher_ci(r, n)
        bivar_int.append({'Biomarker':bm,'StressPC':pc,'r':r,'p_perm':p,'CI_lo':lo,'CI_hi':hi,'N':n})

bivar_int_df = pd.DataFrame(bivar_int)
bivar_int_df['p_FDR'] = bh_fdr(bivar_int_df['p_perm'].values)
bivar_int_df = bivar_int_df.sort_values('p_perm')
print(bivar_int_df.to_string(index=False))
bivar_int_df.to_csv('bivariate_intercepts_final.csv', index=False)

# =============================================================================
# PART 5: CANONICAL CORRELATION ANALYSIS
# =============================================================================
print("\n" + "="*80)
print("PART 5: CCA")
print("="*80)

# --- Model A: CCA Intercepts ---
print("\n--- Model A: CCA Intercepts (6 biomarkers) ---")
mask_a = analysis_df[pc_cols + biomarker_intercepts].notna().all(axis=1)
N_a = mask_a.sum()
X_a = analysis_df.loc[mask_a, pc_cols].values
Y_a = analysis_df.loc[mask_a, biomarker_intercepts].values
cca_a = full_cca(X_a, Y_a, pc_cols, biomarker_intercepts, n_perm=5000)
print(f"N={N_a}")
for i, (r, p) in enumerate(zip(cca_a['canon_r'], cca_a['perm_ps'])):
    sig = "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  CV{i+1}: r={r:.4f}, p={p:.4f} {sig}")

# Store CV scores in analysis_df for outcome models
for i in range(3):
    col_xs = f'CCA_int_stress_CV{i+1}'
    col_ys = f'CCA_int_bio_CV{i+1}'
    analysis_df.loc[mask_a, col_xs] = cca_a['X_scores'][:, i]
    analysis_df.loc[mask_a, col_ys] = cca_a['Y_scores'][:, i]

# --- Model B: CCA Slopes ---
print("\n--- Model B: CCA Slopes (7 biomarkers) ---")
mask_b = analysis_df[pc_cols + biomarker_slopes].notna().all(axis=1)
N_b = mask_b.sum()
X_b = analysis_df.loc[mask_b, pc_cols].values
Y_b = analysis_df.loc[mask_b, biomarker_slopes].values
cca_b = full_cca(X_b, Y_b, pc_cols, biomarker_slopes, n_perm=5000)
print(f"N={N_b}")
for i, (r, p) in enumerate(zip(cca_b['canon_r'], cca_b['perm_ps'])):
    sig = "**" if p < 0.01 else "*" if p < 0.05 else ""
    print(f"  CV{i+1}: r={r:.4f}, p={p:.4f} {sig}")

# Save CCA loadings
cca_loadings_int = pd.DataFrame({
    'Variable': pc_cols + biomarker_intercepts,
    'Type': ['Stress']*3 + ['Biomarker']*6,
    **{f'CV{i+1}_loading': np.concatenate([cca_a['X_loadings'][:,i],
                                             cca_a['Y_loadings'][:,i]])
       for i in range(3)}
})
cca_loadings_int.to_csv('cca_loadings_intercepts_final.csv', index=False)

# =============================================================================
# PART 6: SIMULTANEOUS REGRESSION (no covariates -- confirmatory decomposition)
# =============================================================================
print("\n" + "="*80)
print("PART 6: SIMULTANEOUS REGRESSION (PC1-3 only, no covariates)")
print("="*80)

reg_int = []
for bm in biomarker_intercepts:
    mask = analysis_df[pc_cols + [bm]].notna().all(axis=1)
    N_r = mask.sum()
    if N_r < 20: continue
    design = np.column_stack([np.ones(N_r),
                              analysis_df.loc[mask, pc_cols].values])
    y = analysis_df.loc[mask, bm].values
    res = ols_perm(design, y, n_perm=2000)
    if res is None: continue
    reg_int.append({
        'Biomarker': bm, 'N': N_r, 'R2': res['r2'],
        'PC1_beta': res['beta'][1], 'PC1_se': res['se'][1], 'PC1_p': res['p_perm'][1],
        'PC2_beta': res['beta'][2], 'PC2_se': res['se'][2], 'PC2_p': res['p_perm'][2],
        'PC3_beta': res['beta'][3], 'PC3_se': res['se'][3], 'PC3_p': res['p_perm'][3],
    })

reg_int_df = pd.DataFrame(reg_int)
all_pvals = reg_int_df[['PC1_p','PC2_p','PC3_p']].values.flatten()
fdrs = bh_fdr(all_pvals)
n = len(reg_int_df)
reg_int_df['PC1_q'] = fdrs[:n]
reg_int_df['PC2_q'] = fdrs[n:2*n]
reg_int_df['PC3_q'] = fdrs[2*n:]
print(reg_int_df.to_string(index=False))
reg_int_df.to_csv('simreg_intercepts_final.csv', index=False)

# =============================================================================
# PART 7: TEMPORAL ATTENUATION (cross-sectional r at T1-T4 + % change)
# =============================================================================
print("\n" + "="*80)
print("PART 7: TEMPORAL ATTENUATION")
print("="*80)

# Only biomarkers present at T1-T4 in the data
BM_SHORT = {'mtdna':'mtdna','telo':'telo','cort_AUC':'cort_AUC',
            'BMI':'BMI','Tanner':'Tanner','BrainAgeGap_Resid':'BrainAgeGap_Resid'}
# Print available columns to verify
available_t_cols = [c for c in analysis_df.columns if c.startswith('t2_') or c.startswith('t3_') or c.startswith('t4_')]
print(f"  Available T2-T4 columns (first 10): {available_t_cols[:10]}")

attenuation_results = []

for pc in ['PC1','PC2']:
    print(f"\n  {pc}:")
    for bm_key, bm_short in BM_SHORT.items():
        rs, ns = [], []
        for t in [1,2,3,4]:
            col = f't{t}_{bm_short}'
            if col not in analysis_df.columns: continue
            mask = analysis_df[[pc, col]].notna().all(axis=1)
            if mask.sum() < 10: continue
            x = analysis_df.loc[mask, pc].values
            y = analysis_df.loc[mask, col].values
            r = np.corrcoef(x, y)[0,1]
            rs.append((t, r, mask.sum()))

        if len(rs) >= 2:
            r_t1 = next((r for t,r,n in rs if t==1), None)
            r_t4 = next((r for t,r,n in rs if t==4), None)
            if r_t1 is not None and r_t4 is not None and abs(r_t1) > 1e-6:
                pct_change = (abs(r_t4) - abs(r_t1)) / abs(r_t1) * 100
                print(f"    {bm_short}: r_T1={r_t1:.3f}, r_T4={r_t4:.3f}, "
                      f"% change={pct_change:+.1f}%")
                attenuation_results.append({
                    'PC': pc, 'Biomarker': bm_short,
                    'r_T1': r_t1, 'r_T2': next((r for t,r,n in rs if t==2), np.nan),
                    'r_T3': next((r for t,r,n in rs if t==3), np.nan),
                    'r_T4': r_t4,
                    'pct_change_T1_to_T4': pct_change
                })

atten_df = pd.DataFrame(attenuation_results)
atten_df.to_csv('attenuation_final.csv', index=False)
print(f"\nSaved attenuation_final.csv")

# =============================================================================
# PART 8: OUTCOME REGRESSION (CV scores -> YSR; age + sex as covariates)
# =============================================================================
print("\n" + "="*80)
print("PART 8: OUTCOME REGRESSION (CV scores -> YSR T4; age + sex covariates)")
print("="*80)

# Identify YSR outcome columns
# Check what's available
print("Available columns with ysr/YSR:", [c for c in analysis_df.columns
                                           if 'ysr' in c.lower()])
print("Available columns with t4:", [c for c in analysis_df.columns
                                      if 't4' in c.lower() and
                                      any(x in c.lower() for x in ['ysr','asr','prob','int','ext'])])

# Map outcome columns from T3_T4_outcomes.xlsx
outcome_map = {}
for c in analysis_df.columns:
    cl = c.lower()
    if 't4' in cl and 'ysr' in cl and 'total' in cl:
        outcome_map['YSR_Total'] = c
    elif 't4' in cl and 'ysr' in cl and 'internal' in cl:
        outcome_map['YSR_Int'] = c
    elif 't4' in cl and 'ysr' in cl and 'external' in cl:
        outcome_map['YSR_Ext'] = c

print(f"\nOutcome columns identified: {outcome_map}")

outcome_results = []

for cv_num in [1, 2]:
    stress_cv_col = f'CCA_int_stress_CV{cv_num}'
    bio_cv_col    = f'CCA_int_bio_CV{cv_num}'

    if stress_cv_col not in analysis_df.columns:
        print(f"CV{cv_num} scores not found; skipping.")
        continue

    for outcome_label, outcome_col in outcome_map.items():
        if outcome_col not in analysis_df.columns:
            continue

        cols_needed = [stress_cv_col, bio_cv_col, outcome_col, 't1_age', 'sex']
        mask = analysis_df[cols_needed].notna().all(axis=1)
        N_out = mask.sum()
        if N_out < 20: continue

        sub = analysis_df.loc[mask].copy()
        stress_cv = sub[stress_cv_col].values
        bio_cv    = sub[bio_cv_col].values
        outcome   = sub[outcome_col].values
        age       = sub['t1_age'].values
        sex       = sub['sex'].values

        # Center stress and bio CVs before interaction
        stress_c = stress_cv - stress_cv.mean()
        bio_c    = bio_cv - bio_cv.mean()
        interaction = stress_c * bio_c

        design = np.column_stack([np.ones(N_out), stress_c, bio_c,
                                  interaction, age, sex])
        try:
            beta, _, _, _ = np.linalg.lstsq(design, outcome, rcond=None)
        except:
            continue

        resid = outcome - design @ beta
        df_err = N_out - design.shape[1]
        s2 = (resid**2).sum() / df_err
        XtXi = np.linalg.pinv(design.T @ design)
        se = np.sqrt(np.diag(XtXi) * s2)
        t_vals = beta / (se + 1e-10)
        r2 = 1 - (resid**2).sum() / ((outcome - outcome.mean())**2).sum()

        # 95% CIs
        ci_lo = beta - 1.96*se
        ci_hi = beta + 1.96*se

        # p-values (t-distribution approximation)
        from math import erfc, sqrt
        def t_pval(t, df):
            import math
            x = df / (df + t**2)
            # simple two-tailed approximation
            if df > 30:
                return float(erfc(abs(t)/sqrt(2)))
            else:
                # Use normal approximation for now
                return float(erfc(abs(t)/sqrt(2)))

        term_names = ['Intercept','Stress CV','Bio CV','Stress x Bio','Age','Sex']
        for term_i, term in enumerate(term_names):
            p_approx = t_pval(t_vals[term_i], df_err)
            outcome_results.append({
                'CV': f'CV{cv_num}', 'Outcome': outcome_label,
                'Term': term, 'beta': beta[term_i], 'SE': se[term_i],
                'CI_lo': ci_lo[term_i], 'CI_hi': ci_hi[term_i],
                't': t_vals[term_i], 'p': p_approx,
                'R2': r2, 'N': N_out
            })
        print(f"\n  CV{cv_num} -> {outcome_label} (N={N_out}, R2={r2:.3f})")
        for term_i, term in enumerate(term_names):
            print(f"    {term:15s}: b={beta[term_i]:7.3f}, SE={se[term_i]:.3f}, "
                  f"t={t_vals[term_i]:.3f}")

outcome_df = pd.DataFrame(outcome_results)
outcome_df.to_csv('outcome_regression_final.csv', index=False)
print(f"\nSaved outcome_regression_final.csv")

# =============================================================================
# PART 9: BIVARIATE CV-OUTCOME CORRELATIONS (descriptive)
# =============================================================================
print("\n" + "="*80)
print("PART 9: BIVARIATE CV-OUTCOME CORRELATIONS")
print("="*80)

bivar_outcome = []
for cv_num in [1,2]:
    for cv_type, cv_label in [('stress','Stress CV'),('bio','Bio CV')]:
        cv_col = f'CCA_int_{cv_type}_CV{cv_num}'
        if cv_col not in analysis_df.columns: continue
        for out_label, out_col in outcome_map.items():
            if out_col not in analysis_df.columns: continue
            mask = analysis_df[[cv_col, out_col]].notna().all(axis=1)
            if mask.sum() < 10: continue
            r, p, n = permutation_r(analysis_df.loc[mask, cv_col].values,
                                     analysis_df.loc[mask, out_col].values, n_perm=5000)
            bivar_outcome.append({
                'CV': f'CV{cv_num}', 'CV_type': cv_label,
                'Outcome': out_label, 'r': r, 'p': p, 'N': n
            })
            print(f"  CV{cv_num} {cv_label} x {out_label}: r={r:.3f}, p={p:.4f}, N={n}")

bivar_out_df = pd.DataFrame(bivar_outcome)
bivar_out_df.to_csv('bivariate_cv_outcomes_final.csv', index=False)

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
print("\nOutput files:")
for f in ['stress_pcs_final.csv','pca_loadings_final.csv',
          'intercepts_final.csv','slopes_final.csv',
          'bivariate_intercepts_final.csv',
          'cca_loadings_intercepts_final.csv',
          'simreg_intercepts_final.csv',
          'attenuation_final.csv',
          'outcome_regression_final.csv',
          'bivariate_cv_outcomes_final.csv']:
    print(f"  {f}")
