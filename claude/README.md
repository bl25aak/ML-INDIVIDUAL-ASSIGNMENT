# Diabetes classification: balanced accuracy first

Random Forest and XGBoost on the assignment spreadsheet. About 35% of
patients are diabetic, so plain accuracy flatters a model that leans
towards "no diabetes". The headline metrics are therefore **balanced
accuracy** (mean of sensitivity and specificity) and **F1-score**. PR-AUC,
ROC-AUC, recall, precision, F2, MCC, accuracy and TN/FP/FN/TP counts are
reported alongside them.

## Run

```bash
pip install -r requirements.txt
python3 main.py
```

The data is read from `../data/MLNN_assignment_data_2026A.xlsx`. A run
takes about one minute on a laptop CPU, prints no warnings, and writes
`results_summary.json` plus 9 PNG figures (300 DPI, `Dark2`) to
`figures/`. Repeated runs give byte-identical files.

## Code layout

| Part | Role |
|---|---|
| `Settings` (frozen dataclass) | Seed 7, splits, CV folds, search budget, palette, paths |
| `SheetCleaner` | Reads the sheet (blank first row skipped), renames headers, rescues text cells, deduplicates |
| `ZeroAwareCleaner` | First pipeline step (see below) |
| `Scorecard` | Full metric bundle for a fitted model |
| `Study` | Splits, default and tuned models, all figures and diagnostics |

## Steps

1. **Recovery.** 722 text cells are turned into values: 396 feature cells
   (quotes, units, comma decimals, the word "zero") and 326 outcome cells
   in 10 spellings, mapped to 0/1. 157 missing markers (`?`, `N/A`,
   `null`, `-999` and similar) become NaN. Unknown text stops the run.
2. **Deduplication.** 8 exact duplicates are dropped (776 to 768) before
   splitting. The script asserts that none remain.
3. **EDA.** Four charts come from a separate descriptive copy that never
   reaches a model.
4. **Splits.** Stratified 75/25 (576/192) and 65/35 (499/269),
   `random_state=7`. The script asserts that no test row also appears in
   training.
5. **Pipeline.** All imputation happens inside the pipeline, so it is
   fitted on training rows or CV training folds only:
   - `ZeroAwareCleaner` keeps SkinThickness and Insulin zeros as numbers
     and adds `SkinThickness_zero_flag` and `Insulin_zero_flag` (1 when
     the value is 0). Zeros in Glucose, BloodPressure and BMI, and ages
     outside 18 to 100 (the values -25 and 500), become NaN. It learns
     nothing in `fit`.
   - `SimpleImputer(strategy="median")`.
   - `RandomForestClassifier` or `XGBClassifier` (10 inputs).
6. **Tuning.** Each model runs with library defaults (seed fixed) and is
   then tuned with
   `RandomizedSearchCV(n_iter=30, scoring="balanced_accuracy", n_jobs=1,
   random_state=7)` over `StratifiedKFold(5, shuffle=True,
   random_state=7)`. CV also records F1, ROC-AUC and PR-AUC, so the JSON
   holds CV-minus-test gaps for all four, plus refit training scores.
7. **Diagnostics.**
   - Paired confusion matrices.
   - XGBoost train/validation log-loss by round.
   - Random Forest validation and out-of-bag balanced accuracy against
     tree count.
   - Built-in importance (all 10 inputs) and test permutation importance
     (balanced-accuracy drop).
   - TN/FP/FN/TP feature means taken before imputation, each with its
     non-NaN denominator.

   The convergence curves use an 80/20 hold-out cut from the training
   rows only.

## Search spaces

| Model | Distributions |
|---|---|
| Random Forest | `n_estimators` randint(100, 501), `max_depth` {3, 4, 6, 8, 12, None}, `min_samples_split` randint(2, 13), `min_samples_leaf` randint(1, 9), `max_features` {sqrt, log2, 0.5}, `class_weight` {None, balanced} |
| XGBoost | `n_estimators` randint(80, 401), `max_depth` randint(2, 7), `learning_rate` loguniform(0.02, 0.25), `subsample` uniform(0.65, 1.0), `colsample_bytree` uniform(0.6, 1.0), `min_child_weight` randint(1, 7), `scale_pos_weight` uniform(1, 2) |

## Figures

| File | Content |
|---|---|
| `eda_1_class_balance_bar.png` | Class counts: all 768 rows, plus train and test for each split |
| `eda_2_boxen_grid.png` | Boxen plot per feature by outcome |
| `eda_3_spearman_clustermap.png` | Clustered Spearman correlation |
| `eda_4_age_pregnancy_stratified.png` | Patients by age band and by pregnancy count, split by outcome |
| `confusion_tuned_paired.png` | Tuned RF and XGBoost, both splits |
| `convergence_xgboost_logloss.png` | XGBoost log-loss curves |
| `convergence_random_forest.png` | RF validation and OOB balanced accuracy |
| `feature_importance_75_25.png`, `feature_importance_65_35.png` | Built-in and permutation importance |
