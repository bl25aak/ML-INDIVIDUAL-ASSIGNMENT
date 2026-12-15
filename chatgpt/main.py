"""Diabetes classification experiments for the member3 dataset."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             fbeta_score, matthews_corrcoef, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIGURES = ROOT / "figures"
SEED = 7
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "diabetes_pedigree", "age"]
HEADER_MAP = dict(zip(
    ["Pregnancies", "glucose_level (mg/dL)", "Blood Pressure",
     "SKIN_THICKNESS", "Insulin (mu U/ml)", "BMI",
     "Diabetes_Pedigree_Func", "Age", "Outcome / Target"],
    FEATURES + ["outcome"],
))
LABELS = ["0", "1"]
MISSING = {"", "?", "n/a", "missing", "null", "none", "-999"}
TARGET = dict.fromkeys(("1", "positive", "pos", "yes", "true"), 1)
TARGET.update(dict.fromkeys(("0", "negative", "neg", "no", "false"), 0))
ZERO_FIELDS = ["glucose", "blood_pressure", "bmi"]
ERROR_FIELDS = ["glucose", "bmi", "age", "diabetes_pedigree"]


class ClinicalCleaner(BaseEstimator, TransformerMixin):
    """Create zero flags and mask only the designated implausible values."""

    def fit(self, x, y=None):
        self.feature_names_in_ = np.asarray(FEATURES, dtype=object)
        return self

    def transform(self, x):
        frame = pd.DataFrame(x, columns=FEATURES).copy()
        frame["skin_thickness_zero_flag"] = frame.skin_thickness.eq(0).astype(int)
        frame["insulin_zero_flag"] = frame.insulin.eq(0).astype(int)
        for column in ZERO_FIELDS:
            frame.loc[frame[column].eq(0), column] = np.nan
        frame.loc[frame.age.lt(18) | frame.age.gt(100), "age"] = np.nan
        return frame

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES + [
            "skin_thickness_zero_flag", "insulin_zero_flag"
        ], dtype=object)


def parse(value, column):
    """Recover numeric values and standardise target labels."""
    if column == "outcome":
        return TARGET[str(value).strip().lower()]
    if not isinstance(value, str):
        return float(value) if value != -999 else np.nan
    token = value.strip().lower()
    if token in MISSING:
        return np.nan
    if token == "zero":
        return 0.0
    for unit in (" mg/dl", " mmhg", " kg/m2"):
        token = token.removesuffix(unit)
    return float(token.strip('"').replace(",", "."))


def load_data():
    """Parse the Excel worksheet and record recovery and missing counts."""
    raw = pd.read_excel(DATA, sheet_name="Data", header=1,
                        keep_default_na=False)
    raw.columns = raw.columns.str.strip()
    raw = raw.rename(columns=HEADER_MAP)
    parsed = pd.DataFrame(index=raw.index)
    audit = {}
    for column in raw.columns:
        values = raw[column].map(lambda value: parse(value, column))
        text = raw[column].map(lambda value: isinstance(value, str))
        parsed[column] = values
        audit[column] = {
            "recovered": int((text & values.notna()).sum()),
            "missing_tokens": int(values.isna().sum()),
        }
    original_rows = len(parsed)
    duplicate_count = int(parsed.duplicated().sum())
    parsed = parsed.drop_duplicates().reset_index(drop=True)
    assert not parsed.duplicated().any()
    return parsed, {
        "raw_rows": original_rows, "rows_after_deduplication": len(parsed),
        "duplicates_removed": duplicate_count,
        "recovered_total": sum(x["recovered"] for x in audit.values()),
        "missing_token_total": sum(x["missing_tokens"] for x in audit.values()),
        "audit_by_column": audit,
        "class_counts": {str(k): int(v) for k, v in
                         parsed.outcome.value_counts().items()},
        "biological_zeros": {c: int(parsed[c].eq(0).sum())
                             for c in ["glucose", "blood_pressure", "bmi",
                                       "skin_thickness", "insulin"]},
        "impossible_age_count": int((parsed.age.lt(18) |
                                     parsed.age.gt(100)).sum()),
    }


def make_pipeline(model):
    """Fit cleaning and missing-value imputation within each training fold."""
    return Pipeline([
        ("clinical_cleaner", ClinicalCleaner()),
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model),
    ])


def get_metrics(y, prediction, probability):
    """Calculate the complete classification metric suite."""
    return {
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "f1": f1_score(y, prediction, zero_division=0),
        "pr_auc": average_precision_score(y, probability),
        "roc_auc": roc_auc_score(y, probability),
        "recall": recall_score(y, prediction, zero_division=0),
        "precision": precision_score(y, prediction, zero_division=0),
        "f2": fbeta_score(y, prediction, beta=2, zero_division=0),
        "mcc": matthews_corrcoef(y, prediction),
        "accuracy": accuracy_score(y, prediction),
    }


def confusion_data(y, prediction):
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    return dict(zip(("tn", "fp", "fn", "tp"), matrix.ravel().tolist()))


def error_profiles(x, y, prediction):
    """Summarise observed raw test values for each confusion group."""
    flags = {
        "tn": y.eq(0) & (prediction == 0),
        "fp": y.eq(0) & (prediction == 1),
        "fn": y.eq(1) & (prediction == 0),
        "tp": y.eq(1) & (prediction == 1),
    }
    result = {}
    for name, mask in flags.items():
        group = x.loc[mask, ERROR_FIELDS]
        result[name] = {
            "count": int(len(group)),
            "means": {c: float(v) if pd.notna(v) else None
                      for c, v in group.mean().items()},
            "observed_n": {c: int(v) for c, v in group.count().items()},
        }
    return result


def save_figure(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def descriptive_frame(data):
    """Create a separate EDA copy with masked zeros and IQR age fences."""
    frame = data.copy()
    for column in ZERO_FIELDS:
        frame[column] = frame[column].replace(0, np.nan)
    frame.age = frame.age.where(frame.age.between(18, 100))
    return frame


def plot_eda(data, splits):
    colors = sns.color_palette("Dark2")
    desc = descriptive_frame(data)
    fig, ax = plt.subplots(figsize=(10, 5))
    classes = data.outcome.value_counts().sort_index()
    ax.barh(["Negative", "Positive"], classes.values,
            color=[colors[0], colors[1]])
    ax.set(title="Class balance after deduplication", xlabel="Records")
    breakdown = " | ".join(
        f"{name}: train {train[0]}/{train[1]}, test {test[0]}/{test[1]}"
        for name, train, test in splits
    )
    fig.subplots_adjust(bottom=.28)
    fig.text(.5, .06, breakdown, ha="center", fontsize=8)
    save_figure(fig, "eda_class_balance")

    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for column, ax in zip(FEATURES, axes.flat):
        sns.boxplot(data=desc, x="outcome", y=column, palette=colors[:2],
                    ax=ax, hue="outcome", legend=False)
        ax.set_title(column.replace("_", " ").title())
        ax.set_xlabel("Outcome")
    fig.tight_layout()
    save_figure(fig, "eda_feature_boxplots")

    corr = desc.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), k=1),
                cmap="Dark2", annot=True, fmt=".2f", ax=ax)
    ax.set_title("Spearman correlation (lower triangle)")
    save_figure(fig, "eda_spearman")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pregnancy = desc.groupby(
        ["pregnancies", "outcome"], observed=True
    ).size().rename("count").reset_index()
    sns.barplot(data=pregnancy, x="pregnancies", y="count",
                hue="outcome", palette=colors[:2], ax=axes[0])
    axes[0].set(title="Pregnancies by outcome", xlabel="Pregnancies",
                ylabel="Records")
    age_data = desc.assign(age_band=pd.cut(
        desc.age, bins=[18, 30, 40, 50, 101],
        labels=["18–29", "30–39", "40–49", "50+"],
        right=False, include_lowest=True))
    age_counts = age_data.groupby(
        ["age_band", "outcome"], observed=False
    ).size().rename("count").reset_index()
    sns.barplot(data=age_counts, x="age_band", y="count", hue="outcome",
                palette=colors[:2], ax=axes[1])
    axes[1].set(title="Age bands by outcome", xlabel="Age (years)",
                ylabel="Records")
    for ax in axes:
        ax.legend(title="Outcome", labels=["Negative", "Positive"])
    fig.tight_layout()
    save_figure(fig, "eda_pregnancies_outcome")


def safe_params(model):
    params = model.get_params()
    for key, value in params.items():
        if isinstance(value, float) and not np.isfinite(value):
            params[key] = "NaN"
    return params


def fit_result(pipe, train_x, train_y, test_x, test_y, cv, cv_scores):
    pipe.fit(train_x, train_y)
    train_pred = pipe.predict(train_x)
    train_prob = pipe.predict_proba(train_x)[:, 1]
    test_pred = pipe.predict(test_x)
    test_prob = pipe.predict_proba(test_x)[:, 1]
    test_metrics = get_metrics(test_y, test_pred, test_prob)
    return {
        "hyperparameters": safe_params(pipe.named_steps["model"]),
        "train_metrics": get_metrics(train_y, train_pred, train_prob),
        "cv_metrics": {
            key: {"mean": float(np.mean(value)),
                  "std": float(np.std(value))}
            for key, value in cv_scores.items()
        },
        "cv_to_test_gaps": {
            key: test_metrics[key] - float(np.mean(cv_scores[f"test_{key}"]))
            for key in ("balanced_accuracy", "roc_auc")
        },
        "test_metrics": test_metrics,
        "confusion_counts": confusion_data(test_y, test_pred),
        "error_profiles": error_profiles(test_x, test_y, test_pred),
    }


def plot_model(pipe, result, name, split, train_x, train_y):
    colors = sns.color_palette("Dark2")
    cm = result["confusion_counts"]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                annot=True, fmt="d", cmap="Dark2", cbar=False,
                xticklabels=LABELS, yticklabels=LABELS, ax=ax)
    ax.set(title=f"{name} confusion matrix {split}",
           xlabel="Predicted", ylabel="Observed")
    save_figure(fig, f"cm_{name}_{split.replace('/', '_')}")

    model = pipe.named_steps["model"]
    names = ClinicalCleaner().get_feature_names_out()
    importance = pd.Series(
        model.feature_importances_, index=names
    ).sort_values()
    result["feature_importances"] = {
        str(k): float(v) for k, v in importance.items()
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    importance.plot.barh(ax=ax, color=colors[0])
    ax.set(title=f"{name} feature importance {split}", xlabel="Importance")
    save_figure(fig, f"importance_{name}_{split.replace('/', '_')}")

    a, b, ya, yb = train_test_split(
        train_x, train_y, test_size=.2, stratify=train_y,
        random_state=SEED,
    )
    tuned_params = result["best_params"]
    best_count = tuned_params["model__n_estimators"]
    tree_counts = sorted(set([25, 50, 100, 150, 200, best_count]))
    train_scores, valid_scores = [], []
    for count in tree_counts:
        candidate = clone(pipe).set_params(model__n_estimators=count)
        candidate.fit(a, ya)
        train_scores.append(balanced_accuracy_score(
            ya, candidate.predict(a)))
        valid_scores.append(balanced_accuracy_score(
            yb, candidate.predict(b)))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(tree_counts, train_scores, marker="o", label="Training",
            color=colors[0])
    ax.plot(tree_counts, valid_scores, marker="o", label="Validation",
            color=colors[1])
    ax.axvline(best_count, color=colors[2], linestyle="--",
               label=f"Tuned trees = {best_count}")
    ax.set(xlabel="Number of trees", ylabel="Balanced accuracy",
           title=f"{name.upper()} convergence ({split})")
    ax.legend()
    save_figure(fig, f"convergence_{name}_{split.replace('/', '_')}")


def run_split(data, label, fraction):
    x, y = data[FEATURES], data.outcome
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=fraction, stratify=y, random_state=SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    specs = {
        "rf": (RandomForestClassifier(random_state=SEED, n_jobs=1),
               {"model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 6, 10, 14, 18],
                "model__min_samples_leaf": [1, 2, 4]}),
        "xgb": (XGBClassifier(random_state=SEED, n_jobs=1,
                              eval_metric="logloss"),
                {"model__n_estimators": [75, 125, 175, 225, 275],
                 "model__max_depth": [2, 3, 4],
                 "model__learning_rate": [.03, .08, .15]}),
    }
    result = {
        "train_shape": list(x_train.shape),
        "test_shape": list(x_test.shape),
        "train_class_counts": {str(k): int(v) for k, v in
                               y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in
                              y_test.value_counts().items()},
        "models": {},
    }
    for name, (estimator, params) in specs.items():
        pipe = make_pipeline(estimator)
        search = RandomizedSearchCV(
            pipe, params, n_iter=30, cv=cv,
            scoring={"balanced_accuracy": "balanced_accuracy",
                     "roc_auc": "roc_auc"}, refit="balanced_accuracy",
            n_jobs=1, random_state=SEED,
            return_train_score=True,
        )
        search.fit(x_train, y_train)
        best = search.best_estimator_
        predictions = best.predict(x_test)
        probabilities = best.predict_proba(x_test)[:, 1]
        idx = int(search.best_index_)
        fold_scores = [
            float(search.cv_results_[f"split{fold}_test_balanced_accuracy"][idx])
            for fold in range(5)
        ]
        train_scores = [
            float(search.cv_results_[f"split{fold}_train_balanced_accuracy"][idx])
            for fold in range(5)
        ]
        test_score = get_metrics(y_test, predictions, probabilities)
        tuned = fit_result(
            best, x_train, y_train, x_test, y_test, cv,
            {"test_balanced_accuracy": [search.cv_results_[
                "mean_test_balanced_accuracy"][idx]],
             "test_roc_auc": [search.cv_results_["mean_test_roc_auc"][idx]]},
        )
        tuned["winning_candidate_cv"] = {
            "fold_scores": fold_scores,
            "mean": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores)),
            "train_fold_mean": float(np.mean(train_scores)),
        }
        tuned["cv_to_test_gaps"]["balanced_accuracy"] = (
            test_score["balanced_accuracy"] - tuned["winning_candidate_cv"]["mean"]
        )
        tuned["best_params"] = search.best_params_
        baseline = make_pipeline(estimator).fit(x_train, y_train)
        base_pred = baseline.predict(x_test)
        base_prob = baseline.predict_proba(x_test)[:, 1]
        result["models"][name] = {
            "baseline": {"test_metrics": get_metrics(
                y_test, base_pred, base_prob)},
            "tuned": tuned,
        }
        plot_model(best, tuned, name, label, x_train, y_train)
    return result


def main():
    sns.set_theme(style="whitegrid")
    FIGURES.mkdir(exist_ok=True)
    data, audit = load_data()
    assert audit["recovered_total"] == 722
    splits = []
    for label, size in (("75/25", .25), ("65/35", .35)):
        _, _, train_y, test_y = train_test_split(
            data[FEATURES], data.outcome, test_size=size,
            stratify=data.outcome, random_state=SEED)
        splits.append((label, train_y.value_counts().to_dict(),
                       test_y.value_counts().to_dict()))
    plot_eda(data, splits)
    results = {
        label: run_split(data, label, size)
        for label, size in (("75/25", .25), ("65/35", .35))
    }
    output = {"data": audit, "seed": SEED, "splits": results}
    (ROOT / "results_summary.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n")
    for label, split in results.items():
        for name, models in split["models"].items():
            print(label, name, models["tuned"]["test_metrics"])


if __name__ == "__main__":
    main()
