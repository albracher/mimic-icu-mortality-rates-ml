# Predicting ICU Mortality from the First 24 Hours

This was the ML/DL assignment for AI 380H - Fall 2026. We had to apply ML/DL to the full MIMIC-III database on anything except readmission or length of stay, so I went with in-hospital mortality.

For this assignment, I decided to look at whether ML/DL models could beat SAPS-II (Simplified Acute Physiology Score II) at predicting death using only the first 24 hours of a patient's first ICU stay. I also added two sub-portions: predicting survival out to 90 days, and clustering patients into types.

## Data

* Full MIMIC-III, plus the derived first-day tables from [mimic-code](https://github.com/MIT-LCP/mimic-code)
* Adults on their first ICU stay, staying at least 24 hours bc. keeping only the first stay means the same patient can't end up in both the training and test data sets.
* First-day vitals and labs as features
* 70/15/15 train/validation/test split

Once again, the data isn't in the repo bc. the full MIMIC-III database needs a PhysioNet account and a signed data use agreement. 

## What'd I do?

Within my notebook, I split the work into three parts:

* **Mortality:** compared seven ML and DL models (including logistic regression, random forest, gradient boosting, and a neural net) against SAPS-II, with `GridSearchCV` for tuning. I looked at AUROC, calibration, thresholds, feature importance, and how the models did across subgroups.
* **Survival:** Cox and Weibull models vs. gradient boosting, using C-index
* **Clustering:** PCA, then K-means, with t-SNE to visualize

## What'd I find?

Gradient boosting and random forest got a test AUROC of 0.872, compared to 0.788 for SAPS-II, and the confidence intervals didn't overlap. The top four models were basically tied though.

The best model at ranking patients was also poorly calibrated, so a good AUROC didn't mean its probabilities were trustworthy. Performance also dropped for older patients and for patients with psych diagnoses.

For survival, gradient boosting got a C-index of 0.821 vs. about 0.76 for Cox and Weibull.

Clustering gave six patient groups, with mortality from 6% to 52%. The one that surprised me was a sedated, ventilated group with low mortality, which is probably post-surgery patients.

## How to run?

For this project, Python 3.11 works bc. the notebook reads MIMIC-III from local parquet files using DuckDB.

```bash
pip install duckdb pandas numpy scikit-learn torch lifelines matplotlib seaborn
```

Basically, point the data to the parquet folder then run all cells, or restart kernel + run all cells.

Because DuckDB doesn't guarantee row order, my results changed between reruns until I added `ORDER BY subject_id` to the cohort query.

## Files

* `mimic_mldl.ipynb`: everything (cohort, features, models, survival, clustering)
* `slides.pdf`: the presentation

## Notes
* One hospital, data from 2001 to 2012
* Patients who died in the first day aren't included
* The clusters are patterns in the data, not real clinical categories
