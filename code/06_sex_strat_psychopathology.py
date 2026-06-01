#!/usr/bin/env python3
"""
Sex-stratified CCA: females CV1 -> T4 YSR psychopathology
Same OLS approach as main analysis and theory-driven analysis.
Predictors: stress_cv1, bio_cv1, stress*bio, age, sex (dropped since females only)
"""
import numpy as np
import pandas as pd
from scipy import stats

DATA = '/sessions/brave-charming-carson/mnt/BioAgingComposite'

# Load female CV scores
scores   = pd.read_csv(f'{DATA}/sex_strat_scores_female.csv')
outcomes = pd.read_excel(f'{DATA}/T3_T4_outcomes.xlsx')
age_df   = pd.read_csv(f'{DATA}/biomarkers_mice_imputed_R.csv')[['SubID','t1_age']]

df = scores\
    .merge(outcomes[['SubID','T4_YSR_Total','T4_YSR_Internalizing','T4_YSR_Externalizing']], on='SubID')\
    .merge(age_df, on='SubID')

print(f"Females merged N = {len(df)}")
print(f"N with T4 YSR Total: {df['T4_YSR_Total'].notna().sum()}")

def run_ols(stress_cv, bio_cv, outcome, age):
    """
    outcome ~ stress_cv_c + bio_cv_c + stress_cv_c*bio_cv_c + age
    (sex dropped since females only)
    """
    stress_c = stress_cv - stress_cv.mean()
    bio_c    = bio_cv    - bio_cv.mean()
    interact = stress_c * bio_c

    X = np.column_stack([np.ones(len(outcome)), stress_c, bio_c, interact, age])
    y = outcome

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid  = y - X @ beta
    df_err = len(y) - X.shape[1]
    s2     = (resid**2).sum() / df_err
    XtXi   = np.linalg.pinv(X.T @ X)
    se     = np.sqrt(np.diag(XtXi) * s2)
    t_vals = beta / (se + 1e-10)
    p_vals = [2 * stats.t.sf(abs(t), df_err) for t in t_vals]
    ci_lo  = beta - stats.t.ppf(0.975, df_err) * se
    ci_hi  = beta + stats.t.ppf(0.975, df_err) * se
    r2     = 1 - (resid**2).sum() / ((y - y.mean())**2).sum()

    terms = ['Intercept', 'Stress CV1', 'Bio CV1', 'Stress x Bio', 'Age']
    return {
        't': dict(zip(terms, t_vals)),
        'p': dict(zip(terms, p_vals)),
        'b': dict(zip(terms, beta)),
        'se': dict(zip(terms, se)),
        'ci_lo': dict(zip(terms, ci_lo)),
        'ci_hi': dict(zip(terms, ci_hi)),
        'R2': r2,
        'N': len(y),
        'df': df_err,
    }

outcomes_map = {
    'YSR Total':         'T4_YSR_Total',
    'YSR Internalizing': 'T4_YSR_Internalizing',
    'YSR Externalizing': 'T4_YSR_Externalizing',
}

print("\n=== FEMALES CV1 -> T4 PSYCHOPATHOLOGY ===\n")

for label, col in outcomes_map.items():
    mask = df[['stress_cv1','bio_cv1', col, 't1_age']].notna().all(axis=1)
    sub  = df[mask]
    res  = run_ols(
        sub['stress_cv1'].values,
        sub['bio_cv1'].values,
        sub[col].values,
        sub['t1_age'].values,
    )
    print(f"--- {label} (N={res['N']}, R²={res['R2']:.3f}) ---")
    for term in ['Stress CV1', 'Bio CV1', 'Stress x Bio']:
        b  = res['b'][term]
        se = res['se'][term]
        lo = res['ci_lo'][term]
        hi = res['ci_hi'][term]
        t  = res['t'][term]
        p  = res['p'][term]
        p_str = f"{p:.4f}" if p >= 0.0001 else "<.0001"
        print(f"  {term:<15} β={b:+.3f}  SE={se:.3f}  95%CI [{lo:+.3f}, {hi:+.3f}]  t={t:+.3f}  p={p_str}")
    print()
