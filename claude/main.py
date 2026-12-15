"""Balanced-accuracy study of Random Forest and XGBoost on diabetes data.

The script is organised around three small classes:

* ``SheetCleaner`` turns the messy spreadsheet into a numeric frame
  (722 text cells rescued, 157 missing markers to NaN, 10 outcome
  spellings to 0/1) and removes the 8 exact duplicate rows.
* ``ZeroAwareCleaner`` is the first ``Pipeline`` step. It keeps zeros in
  SkinThickness and Insulin as values but adds a binary flag for each,
  and turns zeros in Glucose, BloodPressure and BMI plus ages outside
  18 to 100 into NaN. A median ``SimpleImputer`` follows, so every
  learned statistic comes from training rows only.
* ``Study`` runs both stratified splits (75/25 and 65/35, seed 7), the
  default and ``RandomizedSearchCV``-tuned models, and every chart.

Run ``python3 main.py``; outputs go to ``figures/`` and
``results_summary.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Settings:
    """Fixed experimental choices."""

    seed: int = 7
    workbook: Path = ROOT.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
    sheet: str = "Data"
    splits: tuple[tuple[str, float], ...] = (("75/25", 0.25), ("65/35", 0.35))
    folds: int = 5
    n_iter: int = 30
    scoring: str = "balanced_accuracy"
    age_bounds: tuple[float, float] = (18.0, 100.0)
    holdout_share: float = 0.20
    perm_repeats: int = 15
    palette: str = "Dark2"
    dpi: int = 300
    fig_dir: Path = ROOT / "figures"
    out_json: Path = ROOT / "results_summary.json"


SETTINGS = Settings()

HEADER_MAP = {
    "Pregnancies ": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    " Age ": "Age",
    "Outcome / Target": "Outcome",
}
TARGET = "Outcome"
FEATURES = [name for name in HEADER_MAP.values() if name != TARGET]
NAN_ZERO_COLS = ("Glucose", "BloodPressure", "BMI")
FLAG_ZERO_COLS = ("SkinThickness", "Insulin")
MODEL_INPUTS = FEATURES + [f"{c}_zero_flag" for c in FLAG_ZERO_COLS]

MISSING_MARKERS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
LABEL_WORDS = {
    **dict.fromkeys(["1", "yes", "pos", "positive", "true"], 1),
    **dict.fromkeys(["0", "no", "neg", "negative", "false"], 0),
}

# Independent search spaces (sampled 30 times each).
SEARCH_SPACE: dict[str, dict[str, Any]] = {
    "RandomForest": {
        "clf__n_estimators": randint(100, 501),
        "clf__max_depth": [3, 4, 6, 8, 12, None],
        "clf__min_samples_split": randint(2, 13),
        "clf__min_samples_leaf": randint(1, 9),
        "clf__max_features": ["sqrt", "log2", 0.5],
        "clf__class_weight": [None, "balanced"],
    },
    "XGBoost": {
        "clf__n_estimators": randint(80, 401),
        "clf__max_depth": randint(2, 7),
        "clf__learning_rate": loguniform(0.02, 0.25),
        "clf__subsample": uniform(0.65, 0.35),
        "clf__colsample_bytree": uniform(0.6, 0.4),
        "clf__min_child_weight": randint(1, 7),
        "clf__scale_pos_weight": uniform(1.0, 1.0),
    },
}


def describe(space: dict[str, Any]) -> dict[str, Any]:
    """Readable, address-free description of a search space."""
    out = {}
    for key, dist in space.items():
        name = key.replace("clf__", "")
        if isinstance(dist, list):
            out[name] = dist
        else:
            frozen = dist.dist.name
            args = ", ".join(f"{a:g}" for a in dist.args)
            out[name] = f"{frozen}({args})"
    return out


# ---------------------------------------------------------------------------
# Data recovery
# ---------------------------------------------------------------------------
class SheetCleaner:
    """Parse, recover and deduplicate the raw workbook."""

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self.log: dict[str, Any] = {}

    @staticmethod
    def _numeric(cell: object) -> bool:
        return isinstance(cell, (int, float)) and not isinstance(cell, bool)

    def read(self) -> pd.DataFrame:
        sheet = pd.read_excel(
            self.settings.workbook,
            sheet_name=self.settings.sheet,
            header=1,
            dtype=object,
            keep_default_na=False,
        )
        missing = set(HEADER_MAP) - set(sheet.columns)
        if missing:
            raise KeyError(f"Expected columns not found: {sorted(missing)}")
        return sheet.rename(columns=HEADER_MAP)[list(HEADER_MAP.values())]

    def feature(self, raw: pd.Series) -> pd.Series:
        """Rescue one feature column; unknown text raises."""
        is_num = raw.map(self._numeric)
        text = raw[~is_num].astype(str).str.strip()
        marker = text.str.lower().isin(MISSING_MARKERS)
        rescued = pd.to_numeric(
            text[~marker]
            .str.strip("\"'")
            .str.replace(r"\s*(mg/dl|mmhg|kg/m2)$", "", case=False, regex=True)
            .str.replace(",", ".", regex=False)
            .str.replace(r"^zero$", "0", case=False, regex=True),
            errors="raise",
        )
        values = pd.Series(np.nan, index=raw.index)
        values[is_num] = raw[is_num].astype(float)
        values[rescued.index] = rescued
        numeric_sentinel = values.eq(-999)
        values[numeric_sentinel] = np.nan
        self.log[raw.name] = {
            "numeric_cells": int(is_num.sum() - numeric_sentinel.sum()),
            "recovered_text_cells": len(rescued),
            "missing_markers": int(marker.sum() + numeric_sentinel.sum()),
            "marker_spellings": {
                str(k): int(v)
                for k, v in sorted(text[marker].value_counts().items())
            },
        }
        return values

    def outcome(self, raw: pd.Series) -> pd.Series:
        is_num = raw.map(self._numeric)
        words = raw[~is_num].astype(str).str.strip().str.lower()
        unknown = set(words) - set(LABEL_WORDS)
        if unknown:
            raise ValueError(f"Unknown outcome spellings: {sorted(unknown)}")
        labels = pd.Series(0, index=raw.index, dtype=int)
        labels[is_num] = raw[is_num].astype(int)
        labels[words.index] = words.map(LABEL_WORDS).astype(int)
        spellings = raw[~is_num].map(repr).value_counts()
        self.log[TARGET] = {
            "numeric_cells": int(is_num.sum()),
            "recovered_text_cells": len(words),
            "missing_markers": 0,
            "outcome_spellings": {
                k: int(v) for k, v in sorted(spellings.items())
            },
        }
        return labels

    def run(self) -> tuple[pd.DataFrame, dict[str, Any]]:
        raw = self.read()
        frame = pd.DataFrame({c: self.feature(raw[c]) for c in FEATURES})
        frame[TARGET] = self.outcome(raw[TARGET])

        feat_cells = sum(self.log[c]["recovered_text_cells"] for c in FEATURES)
        tgt_cells = self.log[TARGET]["recovered_text_cells"]
        summary = {
            "per_column": self.log,
            "recovered_feature_cells": feat_cells,
            "recovered_target_cells": tgt_cells,
            "recovered_total_cells": feat_cells + tgt_cells,
            "missing_markers_total": sum(
                v["missing_markers"] for v in self.log.values()
            ),
            "outcome_spelling_count": len(
                self.log[TARGET]["outcome_spellings"]
            ),
        }

        rows_before = len(frame)
        frame = frame.drop_duplicates().reset_index(drop=True)
        left = int(frame.duplicated().sum())
        assert left == 0, "duplicate rows remain after deduplication"
        summary["deduplication"] = {
            "rows_before": rows_before,
            "rows_after": len(frame),
            "removed": rows_before - len(frame),
            "remaining": left,
        }
        summary["after_dedup"] = {
            "missing_per_feature": {
                c: int(frame[c].isna().sum()) for c in FEATURES
            },
            "zero_counts": {
                c: int(frame[c].eq(0).sum())
                for c in NAN_ZERO_COLS + FLAG_ZERO_COLS
            },
            "ages_outside_18_100": sorted(
                float(a) for a in frame["Age"].dropna() if not 18 <= a <= 100
            ),
            "class_counts": {
                str(k): int(v)
                for k, v in frame[TARGET].value_counts().sort_index().items()
            },
        }
        return frame, summary


# ---------------------------------------------------------------------------
# Pipeline step
# ---------------------------------------------------------------------------
class ZeroAwareCleaner(BaseEstimator, TransformerMixin):
    """Flag Skin/Insulin zeros, blank impossible Glucose/BP/BMI/Age.

    Stateless: ``fit`` learns nothing from the data, so it cannot leak.
    SkinThickness and Insulin keep their zero values and gain a 0/1
    ``*_zero_flag`` column each. Zeros in Glucose, BloodPressure and BMI
    and ages outside ``age_bounds`` become NaN for the imputer.
    """

    def __init__(
        self,
        flag_cols: tuple[str, ...] = FLAG_ZERO_COLS,
        nan_cols: tuple[str, ...] = NAN_ZERO_COLS,
        age_bounds: tuple[float, float] = SETTINGS.age_bounds,
    ):
        self.flag_cols = flag_cols
        self.nan_cols = nan_cols
        self.age_bounds = age_bounds

    def fit(self, X: pd.DataFrame, y: Any = None) -> ZeroAwareCleaner:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for col in self.flag_cols:
            out[f"{col}_zero_flag"] = out[col].eq(0).astype(float)
        nan_cols = list(self.nan_cols)
        out[nan_cols] = out[nan_cols].mask(out[nan_cols].eq(0))
        low, high = self.age_bounds
        out["Age"] = out["Age"].where(out["Age"].between(low, high))
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        extra = [f"{c}_zero_flag" for c in self.flag_cols]
        return np.asarray(list(self.feature_names_in_) + extra, dtype=object)


def build_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Zero-aware cleaner -> median imputer -> classifier."""
    return Pipeline(
        [
            ("zeros", ZeroAwareCleaner()),
            ("median", SimpleImputer(strategy="median")),
            ("clf", estimator),
        ]
    )


def fresh_estimators(seed: int = SETTINGS.seed) -> dict[str, BaseEstimator]:
    return {
        "RandomForest": RandomForestClassifier(random_state=seed, n_jobs=1),
        "XGBoost": XGBClassifier(
            random_state=seed, n_jobs=1, eval_metric="logloss"
        ),
    }


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
LEAD_METRICS = ("balanced_accuracy", "f1")
ALL_METRICS = LEAD_METRICS + (
    "pr_auc",
    "roc_auc",
    "recall",
    "precision",
    "f2",
    "mcc",
    "accuracy",
)
CV_SCORERS = {
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


@dataclass
class Scorecard:
    """Metric bundle for one fitted model on one set of rows."""

    values: dict[str, float]
    confusion: dict[str, int]

    @classmethod
    def evaluate(cls, model: Pipeline, X: pd.DataFrame, y: pd.Series):
        pred = model.predict(X)
        prob = model.predict_proba(X)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        raw = {
            "balanced_accuracy": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
            "pr_auc": average_precision_score(y, prob),
            "roc_auc": roc_auc_score(y, prob),
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0),
            "mcc": matthews_corrcoef(y, pred),
            "accuracy": accuracy_score(y, pred),
        }
        return cls(
            {k: round(float(raw[k]), 4) for k in ALL_METRICS},
            {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        )

    def as_dict(self) -> dict[str, Any]:
        return {**self.values, "confusion": self.confusion}


def plain(value: Any) -> Any:
    """Convert numpy scalars from sampled params into JSON-safe values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 4)
    return value


def cv_gap(cv: dict[str, float], test: Scorecard) -> dict[str, float]:
    """CV mean minus test value (positive = CV was optimistic)."""
    return {k: round(cv[k] - test.values[k], 4) for k in CV_SCORERS}


# ---------------------------------------------------------------------------
# Study
# ---------------------------------------------------------------------------
@dataclass
class SplitResult:
    name: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    tuned: dict[str, Pipeline] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)


class Study:
    """Runs splits, tuning and every figure for one cleaned dataset."""

    def __init__(self, data: pd.DataFrame, settings: Settings = SETTINGS):
        self.data = data
        self.cfg = settings
        self.results: list[SplitResult] = []
        self.figures: list[str] = []
        self.colors = sns.color_palette(settings.palette, 8)
        self.cv = StratifiedKFold(
            n_splits=settings.folds, shuffle=True, random_state=settings.seed
        )

    # ---- helpers -------------------------------------------------------
    def save(self, fig: plt.Figure, name: str) -> None:
        self.cfg.fig_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            self.cfg.fig_dir / name,
            dpi=self.cfg.dpi,
            bbox_inches="tight",
            metadata={"Software": None},
        )
        plt.close(fig)
        self.figures.append(f"figures/{name}")

    @staticmethod
    def counts(y: pd.Series) -> dict[str, int]:
        return {
            str(k): int(v) for k, v in y.value_counts().sort_index().items()
        }

    # ---- modelling -----------------------------------------------------
    def run_split(self, name: str, test_size: float) -> SplitResult:
        X, y = self.data[FEATURES], self.data[TARGET]
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=self.cfg.seed
        )
        res = SplitResult(name, X_tr, X_te, y_tr, y_te)
        train_keys = set(map(tuple, X_tr.to_numpy()))
        shared = int(sum(tuple(r) in train_keys for r in X_te.to_numpy()))
        assert shared == 0, "a test row also appears in training"
        res.summary = {
            "test_size": test_size,
            "n_train": len(X_tr),
            "n_test": len(X_te),
            "train_classes": self.counts(y_tr),
            "test_classes": self.counts(y_te),
            "test_rows_also_in_train": shared,
            "models": {},
        }

        for label, est in fresh_estimators(self.cfg.seed).items():
            print(f"  [{name}] {label}: default + randomized search")
            default = build_pipeline(est)
            cv_default = cross_validate(
                default, X_tr, y_tr, cv=self.cv, scoring=CV_SCORERS, n_jobs=1
            )
            default.fit(X_tr, y_tr)
            cv_def_mean = {
                k: round(float(np.mean(cv_default[f"test_{k}"])), 4)
                for k in CV_SCORERS
            }
            test_def = Scorecard.evaluate(default, X_te, y_te)

            search = RandomizedSearchCV(
                build_pipeline(clone(est)),
                SEARCH_SPACE[label],
                n_iter=self.cfg.n_iter,
                scoring={**CV_SCORERS},
                refit=self.cfg.scoring,
                cv=self.cv,
                n_jobs=1,
                random_state=self.cfg.seed,
            )
            search.fit(X_tr, y_tr)
            best = search.best_estimator_
            res.tuned[label] = best
            i = search.best_index_
            cv_tuned = {
                k: round(float(search.cv_results_[f"mean_test_{k}"][i]), 4)
                for k in CV_SCORERS
            }
            test_tuned = Scorecard.evaluate(best, X_te, y_te)
            res.summary["models"][label] = {
                "default": {
                    "cv_mean": cv_def_mean,
                    "train_refit": Scorecard.evaluate(
                        default, X_tr, y_tr
                    ).as_dict(),
                    "test": test_def.as_dict(),
                    "cv_minus_test": cv_gap(cv_def_mean, test_def),
                },
                "tuned": {
                    "best_params": {
                        k.replace("clf__", ""): plain(v)
                        for k, v in sorted(search.best_params_.items())
                    },
                    "cv_mean": cv_tuned,
                    "cv_balanced_accuracy_std": round(
                        float(
                            search.cv_results_["std_test_balanced_accuracy"][i]
                        ),
                        4,
                    ),
                    "train_refit": Scorecard.evaluate(
                        best, X_tr, y_tr
                    ).as_dict(),
                    "test": test_tuned.as_dict(),
                    "cv_minus_test": cv_gap(cv_tuned, test_tuned),
                },
            }
        return res

    # ---- EDA (descriptive copy, never modelled) ------------------------
    def descriptive(self) -> pd.DataFrame:
        view = self.data.copy()
        zero_cols = list(NAN_ZERO_COLS + FLAG_ZERO_COLS)
        view[zero_cols] = view[zero_cols].mask(view[zero_cols].eq(0))
        low, high = self.cfg.age_bounds
        view["Age"] = view["Age"].where(view["Age"].between(low, high))
        return view

    def eda_class_balance(self) -> None:
        groups = [("All rows", self.data[TARGET])]
        for r in self.results:
            groups += [
                (f"{r.name}\ntrain", r.y_train),
                (f"{r.name}\ntest", r.y_test),
            ]
        names = [g[0] for g in groups]
        neg = [int((g[1] == 0).sum()) for g in groups]
        pos = [int((g[1] == 1).sum()) for g in groups]
        x = np.arange(len(groups))
        fig, ax = plt.subplots(figsize=(10, 5))
        b0 = ax.bar(x - 0.2, neg, 0.4, color=self.colors[0], label="Outcome 0")
        b1 = ax.bar(x + 0.2, pos, 0.4, color=self.colors[1], label="Outcome 1")
        ax.bar_label(b0, padding=2, fontsize=9)
        ax.bar_label(b1, padding=2, fontsize=9)
        ax.set_xticks(x, names)
        ax.set_ylabel("Patients")
        ax.set_title(
            f"Class balance: all {len(self.data)} unique rows and each split"
        )
        ax.legend(frameon=False)
        sns.despine(ax=ax)
        self.save(fig, "eda_1_class_balance_bar.png")

    def eda_boxen_grid(self, view: pd.DataFrame) -> None:
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        pal = {0: self.colors[0], 1: self.colors[1]}
        for ax, col in zip(axes.ravel(), FEATURES):
            sns.boxenplot(
                data=view,
                x=TARGET,
                y=col,
                hue=TARGET,
                palette=pal,
                legend=False,
                ax=ax,
            )
            ax.set_title(f"{col} (n={int(view[col].notna().sum())})")
            ax.set_xlabel("Outcome")
        fig.suptitle(
            "Feature spread by outcome (boxen plots, zeros and ages "
            "outside 18-100 left out)",
            y=1.01,
        )
        fig.tight_layout()
        self.save(fig, "eda_2_boxen_grid.png")

    def eda_spearman(self, view: pd.DataFrame) -> None:
        rho = view[FEATURES + [TARGET]].corr(method="spearman")
        grid = sns.clustermap(
            rho,
            cmap=sns.blend_palette(
                [self.colors[2], "white", self.colors[1]], as_cmap=True
            ),
            vmin=-1,
            vmax=1,
            annot=True,
            fmt=".2f",
            linewidths=0.5,
            figsize=(9, 9),
            cbar_kws={"label": "Spearman rho"},
            cbar_pos=(1.02, 0.25, 0.03, 0.45),
        )
        grid.figure.suptitle(
            "Spearman correlation, clustered (pairwise observed values)",
            y=1.02,
        )
        self.save(grid.figure, "eda_3_spearman_clustermap.png")

    def eda_age_pregnancy(self, view: pd.DataFrame) -> None:
        frame = view.assign(
            AgeBand=pd.cut(
                view["Age"],
                [18, 30, 40, 50, 60, 100],
                labels=["18-29", "30-39", "40-49", "50-59", "60+"],
                right=False,
                include_lowest=True,
            ),
            PregBand=pd.cut(
                view["Pregnancies"],
                [-0.5, 0.5, 2.5, 5.5, 8.5, 30],
                labels=["0", "1-2", "3-5", "6-8", "9+"],
            ),
        )
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        for ax, band, title in (
            (axes[0], "AgeBand", "Age band"),
            (axes[1], "PregBand", "Pregnancies"),
        ):
            table = (
                frame.dropna(subset=[band])
                .groupby([band, TARGET], observed=False)
                .size()
                .unstack(fill_value=0)
            )
            table.plot.bar(
                ax=ax, color=[self.colors[0], self.colors[1]], width=0.8
            )
            share = table[1] / table.sum(axis=1)
            for i, s in enumerate(share):
                top = table.iloc[i].max()
                ax.text(i, top + 3, f"{s:.0%} pos", ha="center", fontsize=9)
            ax.set_title(f"{title}: patients by outcome")
            ax.set_xlabel(title)
            ax.set_ylabel("Patients")
            ax.tick_params(axis="x", rotation=0)
            ax.legend(["Outcome 0", "Outcome 1"], frameon=False)
        fig.tight_layout()
        self.save(fig, "eda_4_age_pregnancy_stratified.png")

    # ---- diagnostics ---------------------------------------------------
    def confusion_pair(self) -> None:
        fig, axes = plt.subplots(2, 2, figsize=(10, 9))
        cmap = sns.light_palette(self.colors[0], as_cmap=True)
        for r, res in enumerate(self.results):
            for c, label in enumerate(("RandomForest", "XGBoost")):
                pred = res.tuned[label].predict(res.X_test)
                cm = confusion_matrix(res.y_test, pred, labels=[0, 1])
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap=cmap,
                    cbar=False,
                    square=True,
                    annot_kws={"size": 14},
                    xticklabels=["Pred 0", "Pred 1"],
                    yticklabels=["True 0", "True 1"],
                    ax=axes[r, c],
                )
                t = res.summary["models"][label]["tuned"]["test"]
                axes[r, c].set_title(
                    f"{res.name} tuned {label}\nBal. acc "
                    f"{t['balanced_accuracy']:.3f} | F1 {t['f1']:.3f}"
                )
        fig.tight_layout()
        self.save(fig, "confusion_tuned_paired.png")

    def _inner(self, res: SplitResult):
        return train_test_split(
            res.X_train,
            res.y_train,
            test_size=self.cfg.holdout_share,
            stratify=res.y_train,
            random_state=self.cfg.seed,
        )

    def xgb_curve(self, res: SplitResult, rounds: int = 500) -> dict:
        X_fit, X_val, y_fit, y_val = self._inner(res)
        tuned = res.tuned["XGBoost"]
        prep = clone(tuned[:-1]).fit(X_fit, y_fit)
        A, B = prep.transform(X_fit), prep.transform(X_val)
        params = {
            **tuned.named_steps["clf"].get_params(),
            "n_estimators": rounds,
        }
        booster = XGBClassifier(**params)
        booster.fit(A, y_fit, eval_set=[(A, y_fit), (B, y_val)], verbose=False)
        hist = booster.evals_result()
        val = hist["validation_1"]["logloss"]
        return {
            "train_logloss": [
                round(v, 5) for v in hist["validation_0"]["logloss"]
            ],
            "validation_logloss": [round(v, 5) for v in val],
            "best_round": int(np.argmin(val)) + 1,
            "best_validation_logloss": round(float(min(val)), 4),
            "tuned_n_estimators": int(tuned.named_steps["clf"].n_estimators),
        }

    def rf_curve(self, res: SplitResult) -> dict:
        X_fit, X_val, y_fit, y_val = self._inner(res)
        tuned = res.tuned["RandomForest"]
        prep = clone(tuned[:-1]).fit(X_fit, y_fit)
        A, B = prep.transform(X_fit), prep.transform(X_val)
        base = tuned.named_steps["clf"].get_params()
        sizes, val_ba, oob_ba = [], [], []
        for n in range(25, 501, 25):
            forest = RandomForestClassifier(
                **{**base, "n_estimators": n, "oob_score": True}
            )
            forest.fit(A, y_fit)
            oob_pred = forest.oob_decision_function_.argmax(axis=1)
            sizes.append(n)
            val_ba.append(
                round(balanced_accuracy_score(y_val, forest.predict(B)), 4)
            )
            oob_ba.append(round(balanced_accuracy_score(y_fit, oob_pred), 4))
        return {
            "trees": sizes,
            "validation_balanced_accuracy": val_ba,
            "oob_balanced_accuracy": oob_ba,
            "tuned_n_estimators": int(tuned.named_steps["clf"].n_estimators),
        }

    def convergence_figures(self) -> dict[str, dict]:
        curves = {
            r.name: {
                "xgboost": self.xgb_curve(r),
                "random_forest": self.rf_curve(r),
            }
            for r in self.results
        }
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for ax, (name, cur) in zip(axes, curves.items()):
            x = cur["xgboost"]
            rounds = np.arange(1, len(x["train_logloss"]) + 1)
            ax.plot(
                rounds,
                x["train_logloss"],
                color=self.colors[0],
                label="Inner train",
            )
            ax.plot(
                rounds,
                x["validation_logloss"],
                color=self.colors[1],
                label="Inner validation",
            )
            ax.axvline(
                x["best_round"],
                color="grey",
                ls="--",
                lw=1,
                label=f"Best round {x['best_round']}",
            )
            ax.axvline(
                x["tuned_n_estimators"],
                color=self.colors[2],
                ls=":",
                lw=1.5,
                label=f"Tuned {x['tuned_n_estimators']}",
            )
            ax.set_title(f"{name}: XGBoost log-loss")
            ax.set_xlabel("Boosting round")
            ax.legend(frameon=False)
        axes[0].set_ylabel("Log-loss")
        fig.tight_layout()
        self.save(fig, "convergence_xgboost_logloss.png")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
        for ax, (name, cur) in zip(axes, curves.items()):
            rf = cur["random_forest"]
            ax.plot(
                rf["trees"],
                rf["validation_balanced_accuracy"],
                "o-",
                ms=3,
                color=self.colors[0],
                label="Inner validation",
            )
            ax.plot(
                rf["trees"],
                rf["oob_balanced_accuracy"],
                "s--",
                ms=3,
                color=self.colors[1],
                label="Out-of-bag",
            )
            ax.axvline(
                rf["tuned_n_estimators"],
                color=self.colors[2],
                ls=":",
                lw=1.5,
                label=f"Tuned {rf['tuned_n_estimators']}",
            )
            ax.set_title(f"{name}: Random Forest balanced accuracy")
            ax.set_xlabel("Number of trees")
            ax.legend(frameon=False, loc="lower right")
        axes[0].set_ylabel("Balanced accuracy")
        fig.tight_layout()
        self.save(fig, "convergence_random_forest.png")
        return curves

    def importance(self, res: SplitResult) -> dict[str, Any]:
        out: dict[str, Any] = {}
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        for r, label in enumerate(("RandomForest", "XGBoost")):
            model = res.tuned[label]
            builtin = pd.Series(
                model.named_steps["clf"].feature_importances_,
                index=MODEL_INPUTS,
            ).sort_values()
            perm = permutation_importance(
                model,
                res.X_test,
                res.y_test,
                scoring="balanced_accuracy",
                n_repeats=self.cfg.perm_repeats,
                random_state=self.cfg.seed,
                n_jobs=1,
            )
            pm = pd.Series(perm.importances_mean, index=FEATURES)
            ps = pd.Series(perm.importances_std, index=FEATURES)
            order = pm.sort_values().index
            axes[r, 0].barh(
                builtin.index, builtin.values, color=self.colors[0]
            )
            axes[r, 0].set_title(f"{label}: built-in importance (10 inputs)")
            axes[r, 1].barh(
                order,
                pm[order],
                xerr=ps[order],
                color=self.colors[1],
                ecolor="grey",
            )
            axes[r, 1].axvline(0, color="black", lw=0.8)
            axes[r, 1].set_title(
                f"{label}: test permutation (balanced-accuracy drop)"
            )
            out[label] = {
                "builtin": {k: round(float(v), 4) for k, v in builtin.items()},
                "permutation_mean": {
                    k: round(float(v), 4) for k, v in pm.items()
                },
                "permutation_std": {
                    k: round(float(v), 4) for k, v in ps.items()
                },
            }
        fig.suptitle(f"Feature importance, tuned models, {res.name}", y=1.0)
        fig.tight_layout()
        self.save(fig, f"feature_importance_{res.name.replace('/', '_')}.png")
        return out

    @staticmethod
    def error_means(res: SplitResult, label: str) -> dict[str, Any]:
        """Observed (pre-imputation) feature means per confusion cell."""
        model = res.tuned[label]
        seen = model.named_steps["zeros"].transform(res.X_test)
        pred = model.predict(res.X_test)
        truth = res.y_test.to_numpy()
        cells = {
            "TN": (truth == 0) & (pred == 0),
            "FP": (truth == 0) & (pred == 1),
            "FN": (truth == 1) & (pred == 0),
            "TP": (truth == 1) & (pred == 1),
        }
        report = {}
        for cell, mask in cells.items():
            part = seen.loc[mask, MODEL_INPUTS]
            report[cell] = {
                "patients": int(mask.sum()),
                "features": {
                    col: {
                        "non_nan_n": int(part[col].notna().sum()),
                        "mean": (
                            round(float(part[col].mean()), 3)
                            if part[col].notna().any()
                            else None
                        ),
                    }
                    for col in MODEL_INPUTS
                },
            }
        return report

    # ---- orchestration -------------------------------------------------
    def run(self) -> dict[str, Any]:
        for name, size in self.cfg.splits:
            print(f"\nSplit {name}")
            self.results.append(self.run_split(name, size))
        view = self.descriptive()
        self.eda_class_balance()
        self.eda_boxen_grid(view)
        self.eda_spearman(view)
        self.eda_age_pregnancy(view)
        self.confusion_pair()
        curves = self.convergence_figures()
        diagnostics = {}
        for res in self.results:
            diagnostics[res.name] = {
                "feature_importance": self.importance(res),
                "error_profile": {
                    lab: self.error_means(res, lab) for lab in res.tuned
                },
                "xgboost_convergence": {
                    k: v
                    for k, v in curves[res.name]["xgboost"].items()
                    if not k.endswith("logloss") or k.startswith("best")
                },
                "random_forest_convergence": curves[res.name]["random_forest"],
            }
        return {
            "splits": {r.name: r.summary for r in self.results},
            "diagnostics": diagnostics,
            "figures": self.figures,
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def show_table(results: dict[str, Any]) -> None:
    cols = ("balanced_accuracy", "f1", "pr_auc", "roc_auc", "recall")
    print(
        "\n"
        + f"{'split':<6} {'model':<13} {'stage':<8}"
        + "".join(f"{c[:8]:>10}" for c in cols)
    )
    for split, rec in results["splits"].items():
        for model, stages in rec["models"].items():
            for stage in ("default", "tuned"):
                t = stages[stage]["test"]
                print(
                    f"{split:<6} {model:<13} {stage:<8}"
                    + "".join(f"{t[c]:>10.3f}" for c in cols)
                )


def main() -> None:
    sns.set_theme(style="whitegrid", palette=SETTINGS.palette)
    data, cleaning = SheetCleaner().run()
    for col, log in cleaning["per_column"].items():
        print(
            f"{col:<26} recovered={log['recovered_text_cells']:>4} "
            f"missing_markers={log['missing_markers']:>3}"
        )
    dd = cleaning["deduplication"]
    print(
        f"Recovered {cleaning['recovered_total_cells']} cells "
        f"({cleaning['recovered_feature_cells']} feature + "
        f"{cleaning['recovered_target_cells']} target, "
        f"{cleaning['outcome_spelling_count']} outcome spellings); "
        f"{cleaning['missing_markers_total']} missing markers; "
        f"rows {dd['rows_before']} -> {dd['rows_after']}"
    )
    assert cleaning["recovered_total_cells"] == 722
    assert cleaning["missing_markers_total"] == 157
    assert dd["rows_after"] == 768 and dd["remaining"] == 0

    results = Study(data).run()
    show_table(results)
    summary = {
        "settings": {
            "seed": SETTINGS.seed,
            "splits": dict(SETTINGS.splits),
            "cv": f"StratifiedKFold(n_splits={SETTINGS.folds}, shuffle=True)",
            "search": (
                f"RandomizedSearchCV(n_iter={SETTINGS.n_iter}, "
                f"scoring='{SETTINGS.scoring}', n_jobs=1)"
            ),
            "pipeline": [
                (
                    "ZeroAwareCleaner (Skin/Insulin zero flags; "
                    "Glucose/BP/BMI zeros and Age outside 18-100 to NaN)"
                ),
                "SimpleImputer(strategy='median')",
                "RandomForestClassifier | XGBClassifier",
            ],
            "search_space": {m: describe(s) for m, s in SEARCH_SPACE.items()},
            "palette": SETTINGS.palette,
            "dpi": SETTINGS.dpi,
        },
        "data": {"source": SETTINGS.workbook.name, **cleaning},
        **results,
    }
    SETTINGS.out_json.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"\nWrote {len(results['figures'])} figures and results_summary.json"
    )


if __name__ == "__main__":
    main()
