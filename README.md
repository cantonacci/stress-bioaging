# Early Adversity Imprints Multisystem Biological Aging

**Paper:** "Early Adversity Imprints Multisystem Biological Aging: A Longitudinal Study of Dimensions of Stress and Biomarkers of Aging Across Adolescence"  
**Status:** Under review at *Biological Psychiatry: Global Open Science* (Manuscript ID: BPSGOS-D-26-00103)  
**Authors:** Antonacci et al.

---

## Overview

This repository contains all analysis code and data for a longitudinal study (N=225; four waves spanning ~6 years) examining how specific dimensions of early life stress (ELS) shape multisystem biological aging profiles across adolescence. Using principal components analysis (PCA) to reduce 16 stress exposure measures to three orthogonal dimensions, we applied canonical correlation analysis (CCA) to identify latent stress-biomarker phenotypes linking adversity type to coordinated multi-system aging profiles. Two distinct canonical variates emerged at baseline — a Deprivation Phenotype (CV1) and a Threat Phenotype (CV2) — with the Threat Phenotype prospectively predicting psychopathology six years later.

---

## Repository Structure

```
Manuscript/R1/
├── README.md              ← This file
├── QC_Report.md           ← Full adversarial QC report (all statistics verified)
├── code/                  ← All analysis and figure scripts
│   ├── 01_impute_mice.R                  ← Multiple imputation (MICE)
│   ├── 02_main_analysis.py               ← Primary analysis pipeline
│   ├── 03_theory_driven_cca.py           ← Theory-driven CCA (Supplement)
│   ├── 04_theory_driven_psychopathology.py ← TD psychopathology regression
│   ├── 05_sex_stratified_cca.py          ← Sex-stratified CCA (Supplement)
│   ├── 06_sex_strat_psychopathology.py   ← Female CV1 → T4 psychopathology
│   ├── 07_structural_sensitivity_cca.py  ← Cortical thickness/SA sensitivity CCA
│   ├── fig2a_significance.py             ← Figure 2A: canonical correlation bar chart
│   ├── fig2c_scatterplots.py             ← Figure 2C: CV variate scatterplots
│   ├── fig3_forest_plot.py               ← Figure 3: simultaneous regression forest plot
│   ├── figS2_td_cca_loadings.py          ← Supplement Figure S2: TD CCA loadings
│   └── figS5_structural_sensitivity.py   ← Supplement Figure S5: sensitivity CCA
└── data/
    ├── Raw inputs
    │   ├── biomarkers_raw.xlsx           ← Longitudinal biomarker data (T1–T5)
    │   ├── stressors_raw.xlsx            ← Baseline stress exposure measures (16 items)
    │   └── outcomes_T4.xlsx              ← T4 YSR psychopathology outcomes
    ├── Processed / imputed data
    │   ├── biomarkers_mice_imputed.csv   ← Biomarkers after MICE (m=10, averaged)
    │   ├── stressors_mice_imputed.csv    ← Stressors after MICE (m=10, averaged)
    │   ├── stress_pcs.csv                ← 3-component PCA scores (PC1–PC3)
    │   ├── pca_loadings.csv              ← PCA pattern matrix loadings
    │   ├── biomarker_intercepts.csv      ← Person-specific OLS intercepts (T1 baseline)
    │   └── biomarker_slopes.csv          ← Person-specific OLS slopes (T1–T4/T5)
    └── Results
        ├── cca_loadings_intercepts.csv   ← Primary CCA structure coefficients
        ├── simreg_intercepts.csv         ← Simultaneous regression results
        ├── attenuation.csv               ← Temporal attenuation of stress-biomarker r
        ├── bivariate_cv_outcomes.csv     ← Bivariate CV–psychopathology correlations
        ├── outcome_regression.csv        ← CV → T4 psychopathology regression results
        ├── td_cca_scores.csv             ← Theory-driven CCA variate scores
        ├── sex_strat_scores_female.csv   ← Female-only CCA variate scores
        ├── sex_strat_scores_male.csv     ← Male-only CCA variate scores
        └── structural_sensitivity_scores.csv ← CT/SA sensitivity CCA variate scores
```

---

## Analysis Pipeline

### Step 1 — Multiple Imputation (`01_impute_mice.R`)
**Language:** R (v4.4.2)  
**Package:** `mice` (van Buuren & Groothuis-Oudshoorn, 2011)

Handles missingness in biomarker (avg. 36% across waves) and stress exposure variables using multiple imputation by chained equations (MICE; m=10 imputations, 10 iterations, predictive mean matching). Pooled estimates are computed by averaging across imputed datasets. All primary analyses use the pooled sample (N=225).

**Inputs:** `data/biomarkers_raw.xlsx`, `data/stressors_raw.xlsx`  
**Outputs:** `data/biomarkers_mice_imputed.csv`, `data/stressors_mice_imputed.csv`

---

### Step 2 — Primary Analysis (`02_main_analysis.py`)
**Language:** Python 3 (NumPy, pandas, SciPy, statsmodels)

Runs the full primary analysis pipeline in sequence:

1. **PCA** of 16 stress measures via SVD; parallel analysis (1,000 permutations; 95th percentile) retains 3 components: PC1 (Cumulative Stress & Trauma, 23.3% variance), PC2 (Low Parental Support, 15.5%), PC3 (Neighborhood Disadvantage, 9.6%).

2. **OLS trajectory estimation** — person-specific intercepts (T1 baseline level) and slopes (rate of change T1–T4, or T1–T5 for BMI/brain age gap) for each of six biomarkers: mtDNA copy number, telomere length, cortisol AUC, BMI, pubertal stage (Tanner), brain age gap.

3. **CCA (intercepts model)** — SVD of the cross-covariance matrix between standardized stress PC scores (3 vars) and standardized biomarker intercepts (6 vars). Permutation testing (5,000 permutations; seed=42) evaluates significance of each canonical variate. Two variates are significant: CV1 (Deprivation Phenotype, r=0.392, p<.001) and CV2 (Threat Phenotype, r=0.244, p=.003).

4. **CCA (slopes model)** — identical procedure using biomarker slopes; no significant variates (all ps>.20).

5. **Simultaneous regression** — each baseline biomarker regressed on all three stress PCs jointly.

6. **Temporal attenuation** — bivariate stress-biomarker correlations at each wave to characterize developmental trajectory of associations.

7. **Outcome regression** — CV scores predict T4 YSR psychopathology (Total, Internalizing, Externalizing Problems) via OLS with age and sex as covariates (n=142 with T4 data).

**Key design choices:**
- CCA implemented via SVD of cross-covariance matrix (not via `sklearn` CCA which uses a different algorithm)
- Population standard deviation (`std(ddof=0)`) used for standardization throughout, matching R's `scale()` default
- Sign convention: CV1 oriented so deprivation (PC2) is positive; CV2 oriented so threat (PC1) is positive
- Permutation test uses the same ordinal-position comparison (CV1 compared to CV1 null, not minimum across all CVs)

**Inputs:** `data/biomarkers_mice_imputed.csv`, `data/stressors_mice_imputed.csv`  
**Outputs:** All CSV files in `data/` (stress_pcs, intercepts, slopes, cca_loadings, simreg, attenuation, bivariate_cv_outcomes, outcome_regression)

---

### Step 3 — Theory-Driven CCA (`03_theory_driven_cca.py`, `04_theory_driven_psychopathology.py`)
**Supplement:** CCA with Theory-Driven Adversity Composites

Constructs a priori threat and deprivation composite scores by z-scoring and averaging items assigned to each dimension per the DMAP framework (McLaughlin & Sheridan, 2016). Runs CCA using two composites vs. six biomarker intercepts (identical procedure to primary analysis). CV2 (Threat, r=0.209, p=.003) is significant; CV1 (Deprivation, r=0.245, p=.146) is not. Psychopathology regression mirrors primary analysis using TD CV2 scores.

---

### Step 4 — Sex-Stratified CCA (`05_sex_stratified_cca.py`, `06_sex_strat_psychopathology.py`)
**Supplement:** Sex-Stratified Analyses

Repeats primary intercepts and slopes CCA separately for females (n=132) and males (n=93). Sign convention applied after stratification. Female CV1 (r=0.581, p<.001) is significant; males show trend-level associations (CV1: r=0.455, p=.065; CV2: r=0.311, p=.061). Female CV1 → T4 psychopathology regression uses identical OLS approach without sex covariate (single-sex sample).

---

### Step 5 — Structural Sensitivity CCA (`07_structural_sensitivity_cca.py`)
**Supplement:** Structural Imaging Sensitivity Analysis

Replaces brain age gap (BAG) with age-residualized mean cortical thickness (CT) and total cortical surface area (SA) derived from FreeSurfer ENIGMA outputs. Runs CCA with 7 biomarkers (N=190 with complete data). Two significant variates (CV1: r=0.374, p=.016; CV2: r=0.285, p=.002) replicate the primary deprivation-threat structure.

**Additional input required:** FreeSurfer ENIGMA summary files (`T1_CorticalMeasuresENIGMA_ThickAvg.csv`, `T1_CorticalMeasuresENIGMA_SurfAvg.csv`) from the DevelopmentalBrainAgeModel repository. These contain participant-level hemisphere-averaged cortical thickness and surface area extracted from T1 structural MRI using FreeSurfer v6.0.1.

---

### Figures (`fig*.py`)
Publication-quality figures using Matplotlib with Arial/sans-serif fonts. All figure scripts path to the `data/` directory for inputs and save to the local directory. Dependencies: `matplotlib`, `numpy`, `pandas`. A `figure_export.py` utility (publication-quality PNG/PDF export) is expected at the same level as the script — copy from the main `sci_viz/` helper if running independently.

---

## Dependencies

**R:**
- `mice` (≥ 3.16.0) — van Buuren & Groothuis-Oudshoorn (2011)

**Python (≥ 3.9):**
- `numpy`, `pandas`, `scipy`, `matplotlib`
- `openpyxl` (for reading .xlsx files)

Install Python dependencies:
```bash
pip install numpy pandas scipy matplotlib openpyxl
```

---

## Reproducibility Notes

- All permutation tests use `seed=42` via `numpy.random.default_rng(42)` for full reproducibility.
- CCA is implemented from scratch using `numpy.linalg.svd` rather than `sklearn` to ensure exact cross-covariance SVD formulation. Results will differ from `sklearn.cross_decomposition.CCA` (which uses a different algorithm).
- MICE is stochastic; the imputed datasets in `data/` are the exact files used for all reported analyses. Running `01_impute_mice.R` fresh will produce slightly different imputed values.
- The DevelopmentalBrainAge model (Drobinin et al., 2022; github.com/GitDro/DevelopmentalBrainAge) was used for brain age estimation; pre-trained weights are available at that repository.

---

## Data Availability

Raw participant-level data containing identifiable information (age, sex, demographics) cannot be shared publicly. The processed/derived files in `data/` contain only analysis-ready variables with no direct identifiers. If you need access to the full raw data for replication, please contact the corresponding author.

---

## Citation

If you use this code or data, please cite:

> Antonacci et al. (under review). Early Adversity Imprints Multisystem Biological Aging: A Longitudinal Study of Dimensions of Stress and Biomarkers of Aging Across Adolescence. *Biological Psychiatry: Global Open Science.*

---

## Contact

Chase Antonacci — cantonac@stanford.edu  
[Stanford Neurodevelopment Affect and Psychopathology Lab](https://snaplab.stanford.edu/) (PI: Gotlib), Department of Psychology, Stanford University
