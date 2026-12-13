"""Small CPU MLP with training-only preprocessing and inner AUC stopping."""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, QuantileTransformer, StandardScaler
from torch import nn


@dataclass
class NeuralConfig:
    hidden_dims: tuple[int, ...] = (64, 32)
    numeric_transform: str = "quantile"
    dropout: float = .1
    learning_rate: float = .0015
    weight_decay: float = .0001
    batch_size: int = 4096
    max_epochs: int = 30
    patience: int = 5
    min_delta: float = .00001
    inner_stop_size: float = .15
    seed: int = 42
    n_jobs: int = 8
    refit: bool = True


def signed_log(frame):
    values = np.asarray(frame, dtype=np.float32)
    return np.sign(values) * np.log1p(np.abs(values))


class NeuralPreprocessor:
    def __init__(self, config):
        self.config = config

    def normalize(self, frame):
        frame = frame.drop(columns=["id", "is_fraud"], errors="ignore")
        result = frame.loc[:, self.columns_].copy()
        for column in self.numeric_:
            result[column] = pd.to_numeric(result[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        for column in self.categorical_:
            result[column] = result[column].astype("string").fillna("__MISSING__").astype(str)
        return result

    def fit(self, frame):
        frame = frame.drop(columns=["id", "is_fraud"], errors="ignore")
        self.columns_ = list(frame.columns)
        self.numeric_ = list(frame.select_dtypes(include=["number", "bool"]).columns)
        self.categorical_ = [name for name in self.columns_ if name not in self.numeric_]
        numeric = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
        if self.config.numeric_transform == "quantile":
            numeric.append(("quantile", QuantileTransformer(n_quantiles=min(1000, len(frame)),
                output_distribution="normal", subsample=min(100000, len(frame)), random_state=self.config.seed)))
        elif self.config.numeric_transform == "signed_log":
            numeric.extend([("signed_log", FunctionTransformer(signed_log)), ("scale", StandardScaler())])
        else:
            raise ValueError("numeric_transform must be quantile or signed_log")
        transformers = []
        if self.numeric_:
            transformers.append(("numeric", Pipeline(numeric), self.numeric_))
        if self.categorical_:
            transformers.append(("category", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                max_categories=256, sparse_output=False, dtype=np.float32), self.categorical_))
        self.transformer_ = ColumnTransformer(transformers, sparse_threshold=0)
        self.transformer_.fit(self.normalize(frame))
        return self

    def transform(self, frame):
        values = np.asarray(self.transformer_.transform(self.normalize(frame)), dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite neural inputs after preprocessing")
        return np.ascontiguousarray(values)


def _seed(config):
    torch.set_num_threads(config.n_jobs)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)


def build_model(input_dim, config: NeuralConfig):
    layers = []
    previous = input_dim
    for width in config.hidden_dims:
        layers.extend([nn.Linear(previous, width), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(config.dropout)])
        previous = width
    layers.append(nn.Linear(previous, 1))
    return nn.Sequential(*layers)


def _predict_tensor(model, values, batch_size=16384):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(model(values[start:start + batch_size])).squeeze(1).numpy()
                               for start in range(0, len(values), batch_size)])


def _train(preprocessor, frame, labels, config, epochs, stop=None):
    _seed(config)
    values = torch.from_numpy(preprocessor.transform(frame))
    targets = torch.from_numpy(np.asarray(labels, dtype=np.float32)).reshape(-1, 1)
    model = build_model(values.shape[1], config)
    prevalence = float(np.mean(labels))
    with torch.no_grad():
        model[-1].bias.fill_(np.log(prevalence / (1 - prevalence)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    stopping_values = torch.from_numpy(preprocessor.transform(stop[0])) if stop is not None else None
    history, best_auc, best_epoch, best_state = [], -np.inf, 0, None
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(values))
        total_loss, used = 0., 0
        for start in range(0, len(order), config.batch_size):
            indices = order[start:start + config.batch_size]
            if len(indices) < 2:
                continue  # BatchNorm requires at least two rows in training mode.
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(values[indices]), targets[indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
            used += len(indices)
        record = {"epoch": epoch, "training_bce": total_loss / used,
                  "seconds": round(time.perf_counter() - started, 3)}
        if stop is not None:
            auc = float(roc_auc_score(stop[1], _predict_tensor(model, stopping_values)))
            record["inner_roc_auc"] = auc
            if auc > best_auc + config.min_delta:
                best_auc, best_epoch = auc, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(f"neural inner epoch {epoch}: AUC={auc:.6f}, BCE={record['training_bce']:.6f}", flush=True)
        else:
            best_epoch = epoch
            print(f"neural refit epoch {epoch}/{epochs}: BCE={record['training_bce']:.6f}", flush=True)
        history.append(record)
        if stop is not None and epoch - best_epoch >= config.patience:
            break
    if stop is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, history


@dataclass
class FittedNeural:
    preprocessor: NeuralPreprocessor
    network: nn.Module
    config: NeuralConfig
    fit_info: dict

    def predict_proba(self, frame):
        return predict_model(self, frame)


def fit_fixed(frame, labels, config: NeuralConfig, epochs: int):
    """Fit preprocessing and a fixed-epoch model on the entire supplied fold."""
    if epochs < 1 or len(frame) < 2:
        raise ValueError("Need positive epochs and at least two training rows")
    preprocessor = NeuralPreprocessor(config).fit(frame)
    network, _, history = _train(preprocessor, frame, labels, config, epochs)
    return FittedNeural(preprocessor, network, config,
                        {"training_rows": len(frame), "best_epoch": epochs, "refit": True, "history": history})


def fit_model(frame, labels, config: NeuralConfig | None = None):
    """Select epochs only inside the supplied training fold, optionally refit it."""
    config = config or NeuralConfig()
    started = time.perf_counter()
    labels = np.asarray(labels, dtype=np.int8)
    indices = np.arange(len(frame))
    fitting, stopping = train_test_split(indices, test_size=config.inner_stop_size,
        stratify=labels, random_state=config.seed + 2)
    preprocessor = NeuralPreprocessor(config).fit(frame.iloc[fitting])
    network, best_epoch, history = _train(preprocessor, frame.iloc[fitting], labels[fitting], config,
        config.max_epochs, stop=(frame.iloc[stopping], labels[stopping]))
    info = {"config": asdict(config), "inner_training_rows": len(fitting), "inner_stopping_rows": len(stopping),
            "best_epoch": best_epoch, "epochs_observed": len(history), "inner_history": history,
            "refit": config.refit, "training_rows": len(frame) if config.refit else len(fitting)}
    if config.refit:
        fitted = fit_fixed(frame, labels, config, best_epoch)
        info["refit_history"] = fitted.fit_info["history"]
        fitted.fit_info = info
    else:
        fitted = FittedNeural(preprocessor, network, config, info)
    info["seconds"] = round(time.perf_counter() - started, 3)
    return fitted


def predict_model(fitted: FittedNeural, frame, batch_size=16384):
    probabilities = _predict_tensor(fitted.network, torch.from_numpy(fitted.preprocessor.transform(frame)), batch_size)
    if len(probabilities) != len(frame) or not np.isfinite(probabilities).all():
        raise ValueError("Invalid neural prediction length or probabilities")
    return probabilities
