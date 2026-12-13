"""Reproducible, CPU-only fraud classification with an untouched outer holdout.

Notebook API::
    result = run_training(TrainConfig(data_dir=DATA, output_dir=OUT,
                                     model="lightgbm", evaluate_holdout=False))

Compare ``selection_metrics`` with evaluate_holdout=False first. After choosing
one configuration, call with evaluate_holdout=True and folds=3 once. The outer
score checks the selected configuration; the submission then uses all labels.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from threadpoolctl import threadpool_limits


MODEL_NAMES = ("logistic", "hist", "lightgbm", "catboost", "xgboost")


@dataclass
class TrainConfig:
    data_dir: str | Path
    output_dir: str | Path
    model: str = "hist"
    folds: int = 0
    quick: bool = False
    seed: int = 42
    n_jobs: int = 4
    target: str = "is_fraud"
    id_column: str = "id"
    holdout_size: float = 0.20
    validation_size: float = 0.20
    evaluate_holdout: bool = True
    model_params: dict[str, Any] = field(default_factory=dict)
    # This function must be stateless, target-free and preserve rows/index.
    # Learned feature transforms belong inside a fitted fold preprocessor.
    feature_transform: Callable[[pd.DataFrame], pd.DataFrame] | None = field(
        default=None, repr=False
    )


def available_models() -> dict[str, bool]:
    """Check dependencies without silently substituting another model."""
    available = {"logistic": True, "hist": True}
    for name in ("lightgbm", "catboost", "xgboost"):
        available[name] = importlib.util.find_spec(name) is not None
    return available


class FoldPreprocessor(BaseEstimator, TransformerMixin):
    """Infer types and fit every learned transform using this training fold."""

    def __init__(self, model: str):
        self.model = model

    def _normalize(self, frame: pd.DataFrame) -> pd.DataFrame:
        if set(frame.columns) != set(self.columns_):
            raise ValueError("Feature columns changed between fit and predict.")
        result = frame.loc[:, self.columns_].copy()
        for column in self.numeric_columns_:
            result[column] = pd.to_numeric(result[column], errors="coerce").replace(
                [np.inf, -np.inf], np.nan
            ).astype("float32").replace([np.inf, -np.inf], np.nan)
        for column in self.categorical_columns_:
            # Constant replacement is stateless; no validation category is learned.
            result[column] = result[column].astype("string").fillna("__MISSING__").astype(str)
        return result

    def fit(self, X: pd.DataFrame, y: Any = None):
        self.columns_ = list(X.columns)
        self.numeric_columns_ = list(X.select_dtypes(include=["number", "bool"]).columns)
        self.categorical_columns_ = [c for c in self.columns_ if c not in self.numeric_columns_]
        normalized = self._normalize(X)
        if self.model == "catboost":
            # CatBoost consumes categorical strings natively. Numeric medians
            # are training-only, including for entirely missing columns.
            self.numeric_medians_ = normalized[self.numeric_columns_].median().fillna(0)
            self.categorical_indices_ = [self.columns_.index(c) for c in self.categorical_columns_]
            return self
        numeric_steps: list[tuple[str, Any]] = [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True))
        ]
        if self.model == "logistic":
            numeric_steps.append(("scale", StandardScaler()))
        categorical_encoder: Any
        if self.model in ("logistic", "xgboost"):
            categorical_encoder = OneHotEncoder(
                handle_unknown="ignore", min_frequency=5, max_categories=256,
                sparse_output=True, dtype=np.float32,
            )
        else:
            # Native categorical HGB/LightGBM, with at most 254 finite codes.
            # Unknown categories become missing rather than an ordinal rank.
            categorical_encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=np.nan,
                encoded_missing_value=np.nan, max_categories=254,
                dtype=np.float32,
            )
        transformers = []
        if self.numeric_columns_:
            transformers.append(("numeric", Pipeline(numeric_steps), self.numeric_columns_))
        if self.categorical_columns_:
            transformers.append(("categorical", categorical_encoder, self.categorical_columns_))
        self.transformer_ = ColumnTransformer(transformers, sparse_threshold=1.0)
        self.transformer_.fit(normalized, y)
        first_categorical = len(self.numeric_columns_)
        self.categorical_indices_ = list(
            range(first_categorical, first_categorical + len(self.categorical_columns_))
        )
        return self

    def transform(self, X: pd.DataFrame):
        normalized = self._normalize(X)
        if self.model == "catboost":
            normalized[self.numeric_columns_] = normalized[self.numeric_columns_].fillna(
                self.numeric_medians_
            )
            return normalized
        transformed = self.transformer_.transform(normalized)
        if self.model == "lightgbm":
            # LightGBM 4.x attaches feature names even to NumPy fit inputs;
            # providing stable names also avoids sklearn 1.8 warning spam.
            return pd.DataFrame(transformed, index=X.index,
                                columns=[f"feature_{i}" for i in range(transformed.shape[1])])
        return transformed


@dataclass
class FittedModel:
    preprocessor: FoldPreprocessor
    estimator: Any
    feature_transform: Callable[[pd.DataFrame], pd.DataFrame] | None
    config: TrainConfig
    best_iteration: int | None

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        features = _feature_frame(frame, self.config)
        predictions = self.estimator.predict_proba(self.preprocessor.transform(features))[:, 1]
        return _check_probabilities(predictions, len(frame))


def _feature_frame(frame: pd.DataFrame, config: TrainConfig) -> pd.DataFrame:
    features = frame.drop(columns=[config.target, config.id_column], errors="ignore").copy()
    if config.feature_transform is not None:
        transformed = config.feature_transform(features.copy())
        if not isinstance(transformed, pd.DataFrame):
            raise TypeError("feature_transform must return a pandas DataFrame.")
        if len(transformed) != len(features) or not transformed.index.equals(features.index):
            raise ValueError("feature_transform must preserve every row and its index.")
        features = transformed
    if not features.columns.is_unique or features.shape[1] == 0:
        raise ValueError("Feature columns must be non-empty and unique.")
    if config.target in features.columns or config.id_column in features.columns:
        raise ValueError("Feature transform must not reintroduce target or identifier.")
    return features


def _make_estimator(config: TrainConfig, prep: FoldPreprocessor, iterations: int | None = None):
    model = config.model
    budget = iterations or (120 if config.quick else 800)

    def parameters(defaults, iteration_key=None):
        values = {**defaults, **config.model_params}
        # Inner stopping chooses the final iteration count; a configured budget
        # must not override it when refitting the complete training partition.
        if iterations is not None and iteration_key is not None:
            values[iteration_key] = iterations
        return values

    if model == "logistic":
        return LogisticRegression(**parameters(dict(C=1.0, max_iter=500 if config.quick else 1500,
                                  solver="lbfgs", random_state=config.seed)))
    if model == "hist":
        return HistGradientBoostingClassifier(**parameters(dict(
            max_iter=iterations or (60 if config.quick else 300), learning_rate=0.07,
            max_leaf_nodes=31, l2_regularization=2.0, early_stopping=False,
            categorical_features=prep.categorical_indices_, random_state=config.seed,
        ), "max_iter"))
    try:
        module = importlib.import_module(model)
    except ImportError as exc:
        raise ImportError(
            f"Requested model {model!r} is unavailable. Install {model}, or choose "
            "'hist'/'logistic'; no model was silently substituted."
        ) from exc
    if model == "lightgbm":
        return module.LGBMClassifier(**parameters(dict(
            n_estimators=budget, learning_rate=0.05, num_leaves=31,
            max_depth=-1, min_child_samples=40, colsample_bytree=0.9,
            subsample=0.9, subsample_freq=1, reg_lambda=2.0,
            n_jobs=config.n_jobs, random_state=config.seed, verbosity=-1,
            deterministic=True, force_col_wise=True, metric="auc",
        ), "n_estimators"))
    if model == "catboost":
        return module.CatBoostClassifier(**parameters(dict(
            iterations=budget, depth=6, learning_rate=0.06, l2_leaf_reg=5.0,
            loss_function="Logloss", eval_metric="AUC", random_seed=config.seed,
            thread_count=config.n_jobs, verbose=False, allow_writing_files=False,
            cat_features=prep.categorical_indices_, task_type="CPU",
        ), "iterations"))
    if model == "xgboost":
        params = dict(
            n_estimators=budget, max_depth=5, learning_rate=0.05,
            min_child_weight=10, subsample=0.9, colsample_bytree=0.9,
            reg_lambda=5.0, tree_method="hist", objective="binary:logistic",
            eval_metric="auc", n_jobs=config.n_jobs, random_state=config.seed,
        )
        return module.XGBClassifier(**parameters(params, "n_estimators"))
    raise ValueError(f"Unknown model {model!r}; expected one of {MODEL_NAMES}.")


def _fit_once(frame: pd.DataFrame, y: np.ndarray, config: TrainConfig,
              iterations: int | None = None, stopping: tuple[pd.DataFrame, np.ndarray] | None = None):
    features = _feature_frame(frame, config)
    prep = FoldPreprocessor(config.model)
    x_train = prep.fit_transform(features, y)
    estimator = _make_estimator(config, prep, iterations)
    kwargs: dict[str, Any] = {}
    if config.model == "lightgbm":
        kwargs["categorical_feature"] = prep.categorical_indices_
    if stopping is not None:
        x_stop = prep.transform(_feature_frame(stopping[0], config))
        y_stop = stopping[1]
        if config.model == "lightgbm":
            module = importlib.import_module("lightgbm")
            kwargs.update(eval_set=[(x_stop, y_stop)], eval_metric="auc",
                          callbacks=[module.early_stopping(50, first_metric_only=True, verbose=False)])
        elif config.model == "catboost":
            kwargs.update(eval_set=(x_stop, y_stop), early_stopping_rounds=50, use_best_model=True)
        elif config.model == "xgboost":
            # XGBoost >= 2.1 moved stopping parameters to the constructor.
            estimator.set_params(early_stopping_rounds=50)
            kwargs.update(eval_set=[(x_stop, y_stop)], verbose=False)
    estimator.fit(x_train, y, **kwargs)
    best: int | None = iterations
    if stopping is not None:
        if config.model == "lightgbm":
            best = int(estimator.best_iteration_ or estimator.n_estimators)
        elif config.model == "catboost":
            best = int(estimator.get_best_iteration()) + 1
        elif config.model == "xgboost":
            best = int(estimator.best_iteration) + 1
    return FittedModel(prep, estimator, config.feature_transform, config, best)


def _fit_model(frame: pd.DataFrame, y: np.ndarray, config: TrainConfig):
    started = time.perf_counter()
    if config.model in ("lightgbm", "catboost", "xgboost"):
        # Neither the selection split nor outer holdout is used for stopping.
        fit_idx, stop_idx = train_test_split(
            np.arange(len(y)), test_size=0.15, stratify=y, random_state=config.seed + 2,
        )
        stopped = _fit_once(frame.iloc[fit_idx], y[fit_idx], config,
                            stopping=(frame.iloc[stop_idx], y[stop_idx]))
        best = max(1, int(stopped.best_iteration or (120 if config.quick else 800)))
        del stopped
        # Recover every training row after choosing the iteration count.
        model = _fit_once(frame, y, config, iterations=best)
    else:
        model = _fit_once(frame, y, config)
    info = {"training_rows": len(frame), "best_iteration": model.best_iteration,
            "seconds": round(time.perf_counter() - started, 3)}
    return model, info


def _check_probabilities(values, expected_rows: int) -> np.ndarray:
    predictions = np.asarray(values, dtype=float).reshape(-1)
    if len(predictions) != expected_rows or not np.isfinite(predictions).all():
        raise ValueError("Predictions have incorrect length or non-finite values.")
    if ((predictions < 0) | (predictions > 1)).any():
        raise ValueError("Predictions must be probabilities between 0 and 1.")
    return predictions


def score_predictions(y_true, y_pred) -> dict[str, float | int]:
    labels = np.asarray(y_true, dtype=int)
    probabilities = _check_probabilities(y_pred, len(labels))
    if np.unique(labels).size != 2:
        raise ValueError("Both target classes are required for ROC-AUC.")
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, np.clip(probabilities, 1e-7, 1 - 1e-7))),
        "rows": int(len(labels)), "positive_rate": float(labels.mean()),
    }


def _load_data(config: TrainConfig):
    directory = Path(config.data_dir)
    required = [directory / name for name in ("train.csv", "test.csv", "sample_submission.csv")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing competition files: " + ", ".join(missing))
    train, test, sample = [pd.read_csv(path) for path in required]
    if config.target not in train or config.target in test:
        raise ValueError("Expected target in train.csv only.")
    for name, frame in (("train", train), ("test", test), ("sample_submission", sample)):
        if config.id_column not in frame or frame[config.id_column].isna().any():
            raise ValueError(f"{name}: identifier column is missing or contains nulls.")
        if not frame[config.id_column].is_unique:
            raise ValueError(f"{name}: identifiers must be unique.")
    if list(sample.columns) != [config.id_column, config.target]:
        raise ValueError("sample_submission columns differ from the configured id/target.")
    if len(sample) != len(test) or set(sample[config.id_column]) != set(test[config.id_column]):
        raise ValueError("Test and sample_submission identifiers do not match exactly.")
    if set(train.columns) - {config.target} != set(test.columns):
        raise ValueError("Train and test feature schemas do not match.")
    if train[config.target].isna().any() or set(train[config.target].unique()) != {0, 1}:
        raise ValueError("Target must contain exactly binary labels 0 and 1, without missing values.")
    return train, test, sample


def _write_predictions(path: Path, frame: pd.DataFrame, labels, predictions,
                       config: TrainConfig, folds=None):
    result = pd.DataFrame({config.id_column: frame[config.id_column].to_numpy(),
                           "y_true": np.asarray(labels), "y_pred": predictions})
    if folds is not None:
        result["fold"] = folds
    result.to_csv(path, index=False)


def _run_training(config: TrainConfig) -> dict[str, Any]:
    if config.model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {MODEL_NAMES}.")
    if config.n_jobs < 1 or not 0 < config.holdout_size < 0.5 or not 0 < config.validation_size < 0.5:
        raise ValueError("Use positive n_jobs and holdout/validation sizes between 0 and 0.5.")
    if config.folds not in (0, 1) and config.folds < 2:
        raise ValueError("folds must be zero or a positive integer.")
    if not available_models()[config.model]:
        raise ImportError(f"{config.model} is unavailable; install it or choose 'hist'/'logistic'.")
    started = time.perf_counter()
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train, test, sample = _load_data(config)
    labels = train[config.target].to_numpy(dtype=np.int8)
    all_indices = np.arange(len(train))
    development, outer = train_test_split(
        all_indices, test_size=config.holdout_size, stratify=labels, random_state=config.seed,
    )
    result: dict[str, Any] = {
        "model": config.model, "seed": config.seed, "train_rows": len(train),
        "test_rows": len(test), "feature_count": None, "selection_metrics": None,
        "holdout_metrics": None, "cv_metrics": None, "fits": [],
        "paths": {"metrics": str(output / "metrics.json")},
        "config": {"folds": config.folds, "quick": config.quick, "n_jobs": config.n_jobs,
                   "holdout_size": config.holdout_size, "validation_size": config.validation_size,
                   "evaluate_holdout": config.evaluate_holdout,
                   "model_params": config.model_params,
                   "feature_transform": getattr(config.feature_transform, "__name__", None)},
    }
    if not config.evaluate_holdout:
        fit_idx, selection_idx = train_test_split(
            development, test_size=config.validation_size, stratify=labels[development],
            random_state=config.seed + 1,
        )
        print(f"{config.model}: comparison fit {len(fit_idx):,}; selection {len(selection_idx):,} rows", flush=True)
        model, fit_info = _fit_model(train.iloc[fit_idx], labels[fit_idx], config)
        predictions = model.predict_proba(train.iloc[selection_idx])
        result["feature_count"] = len(model.preprocessor.columns_)
        result["selection_metrics"] = score_predictions(labels[selection_idx], predictions)
        result["fits"].append({"split": "selection", **fit_info})
        path = output / "selection_predictions.csv"
        _write_predictions(path, train.iloc[selection_idx], labels[selection_idx], predictions, config)
        result["paths"]["selection_predictions"] = str(path)
        print(f"Selection ROC-AUC: {result['selection_metrics']['roc_auc']:.6f}", flush=True)
    else:
        print(f"{config.model}: final development fit {len(development):,}; outer check {len(outer):,} rows", flush=True)
        model, fit_info = _fit_model(train.iloc[development], labels[development], config)
        predictions = model.predict_proba(train.iloc[outer])
        result["feature_count"] = len(model.preprocessor.columns_)
        result["holdout_metrics"] = score_predictions(labels[outer], predictions)
        result["fits"].append({"split": "outer_holdout", **fit_info})
        path = output / "holdout_predictions.csv"
        _write_predictions(path, train.iloc[outer], labels[outer], predictions, config)
        result["paths"]["holdout_predictions"] = str(path)
        del model
        print(f"Outer holdout ROC-AUC: {result['holdout_metrics']['roc_auc']:.6f}", flush=True)
        # Outer check is complete. These submission models may now use all labels.
        if config.folds >= 2:
            if int(np.bincount(labels).min()) < config.folds:
                raise ValueError("Each target class must have at least folds rows.")
            splitter = StratifiedKFold(config.folds, shuffle=True, random_state=config.seed)
            oof = np.full(len(train), np.nan)
            fold_ids = np.full(len(train), -1, dtype=int)
            test_predictions = np.zeros(len(test), dtype=float)
            fold_scores = []
            for fold, (fit_idx, valid_idx) in enumerate(splitter.split(all_indices, labels)):
                print(f"{config.model}: submission fold {fold + 1}/{config.folds}", flush=True)
                fold_model, fit_info = _fit_model(train.iloc[fit_idx], labels[fit_idx], config)
                oof[valid_idx] = fold_model.predict_proba(train.iloc[valid_idx])
                fold_ids[valid_idx] = fold
                test_predictions += fold_model.predict_proba(test) / config.folds
                scores = score_predictions(labels[valid_idx], oof[valid_idx])
                fold_scores.append(scores)
                result["fits"].append({"split": f"cv_fold_{fold}", **fit_info})
                print(f"Fold {fold + 1} ROC-AUC: {scores['roc_auc']:.6f}", flush=True)
                del fold_model
            if (fold_ids < 0).any():
                raise RuntimeError("OOF prediction coverage is incomplete.")
            result["cv_metrics"] = {**score_predictions(labels, oof), "fold_metrics": fold_scores}
            path = output / "oof_predictions.csv"
            _write_predictions(path, train, labels, oof, config, folds=fold_ids)
            result["paths"]["oof_predictions"] = str(path)
        else:
            print(f"{config.model}: full-data submission fit", flush=True)
            full_model, fit_info = _fit_model(train, labels, config)
            test_predictions = full_model.predict_proba(test)
            result["fits"].append({"split": "full_data", **fit_info})
            del full_model
        test_predictions = _check_probabilities(test_predictions, len(test))
        mapping = pd.Series(test_predictions, index=test[config.id_column])
        submission = sample.copy()
        submission[config.target] = submission[config.id_column].map(mapping)
        _check_probabilities(submission[config.target], len(sample))
        path = output / "submission.csv"
        submission.to_csv(path, index=False)
        # Validate the actual persisted file, including ID order and column names.
        persisted = pd.read_csv(path, dtype={config.id_column: sample[config.id_column].dtype})
        if list(persisted.columns) != list(sample.columns) or not persisted[config.id_column].equals(sample[config.id_column]):
            raise ValueError("Saved submission failed identifier/order/column validation.")
        _check_probabilities(persisted[config.target], len(sample))
        result["paths"]["submission"] = str(path)
    result["total_seconds"] = round(time.perf_counter() - started, 3)
    Path(result["paths"]["metrics"]).write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return result


def run_training(config: TrainConfig) -> dict[str, Any]:
    """Run selection-only comparison, or final outer check and full-data submission.

    ``folds`` controls full-data submission ensembles only. OOF metrics from the
    full-data ensemble are descriptive; they are not another untouched holdout.
    All splits are deterministic and shared by raw/engineered comparisons.
    """
    with threadpool_limits(limits=max(1, config.n_jobs)):
        return _run_training(config)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Compare or train a fraud classifier")
    train_parser.add_argument("--data-dir", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--model", choices=MODEL_NAMES, default="hist")
    train_parser.add_argument("--folds", type=int, default=0)
    train_parser.add_argument("--quick", action="store_true")
    train_parser.add_argument("--selection-only", action="store_true")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--n-jobs", type=int, default=4)
    train_parser.add_argument("--target", default="is_fraud")
    train_parser.add_argument("--id-column", default="id")
    train_parser.add_argument("--model-params", type=json.loads, default={},
                              help="JSON model parameter overrides; inner stopping still controls refit iterations")
    arguments = vars(parser.parse_args(argv))
    arguments.pop("command")
    arguments["evaluate_holdout"] = not arguments.pop("selection_only")
    result = run_training(TrainConfig(**arguments))
    print(json.dumps(result, ensure_ascii=False, indent=2))


# The same source can be pasted into an IPython/Kaggle notebook code cell.
if __name__ == "__main__" and "__file__" in globals():
    main()
