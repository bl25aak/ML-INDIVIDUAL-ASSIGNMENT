# Diabetes classification

Run `python3 main.py` from this directory. Install dependencies with
`python3 -m pip install -r requirements.txt`.

The script reads the workbook at `../data/MLNN_assignment_data_2026A.xlsx`,
recovers messy values, removes exact duplicate rows, and evaluates
Random Forest and XGBoost on stratified 75/25 and 65/35 splits.

Pipeline cleaning adds flags for SkinThickness and Insulin zeros, masks
the specified glucose, blood pressure, BMI and age values, then applies
median imputation within each training fold. EDA cleaning is performed
on a separate descriptive copy.

The run writes `results_summary.json` with data audit counts, model
metrics, confusion counts and observed test error group means. It writes
four EDA plots and model confusion, importance and convergence figures
as 300 DPI PNGs in `figures/`.
