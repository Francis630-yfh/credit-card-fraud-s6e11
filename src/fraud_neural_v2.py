"""CPU residual neural classifier with fold-local spline and exact-value features.

A regularized additive logistic model supplies fixed base logits.  The neural
branch starts at zero and learns interactions rather than relearning all main
effects from a rare target.  All encoders/base models fit the supplied fold.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from torch import nn

from fraud_additive import AdditiveFeatureFrame, CONTINUOUS_COLUMNS, DISCRETE_COLUMNS


@dataclass
class NeuralV2Config:
    n_knots: int = 20
    base_C: float = .1
    hidden_dim: int = 128
    blocks: int = 1
    dropout: float = .15
    exact_embeddings: bool = False
    embedding_dim: int = 8
    exact_min_frequency: int = 20
    embedding_l2: float = 0.
    network_l2: float = 0.
    learning_rate: float = .001
    weight_decay: float = .01
    batch_size: int = 4096
    max_epochs: int = 50
    patience: int = 8
    inner_stop_size: float = .15
    min_delta: float = .00001
    n_jobs: int = 8
    seed: int = 42


class V2Preprocessor:
    def __init__(self, config):
        self.config = config

    def fit(self, frame, labels):
        self.row_ = AdditiveFeatureFrame(interactions=False)
        source = self.row_.fit_transform(frame)
        continuous = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("splines", SplineTransformer(n_knots=self.config.n_knots, degree=3,
                knots="quantile", include_bias=False, extrapolation="constant")),
        ])
        self.transform_ = Pipeline([
            ("encode", ColumnTransformer([
                ("numeric", continuous, list(CONTINUOUS_COLUMNS)),
                ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                    dtype=np.float64), list(DISCRETE_COLUMNS)),
            ], sparse_threshold=0)),
            ("scale", StandardScaler()),
        ])
        values = self.transform_.fit_transform(source)
        self.base_ = LogisticRegression(C=self.config.base_C, solver="lbfgs",
            max_iter=450, tol=1e-6, random_state=self.config.seed)
        self.base_.fit(values, labels)
        self.input_dim_ = values.shape[1]
        self.exact_maps_ = []
        if self.config.exact_embeddings:
            for column in CONTINUOUS_COLUMNS:
                strings = frame[column].astype("string").fillna("__MISSING__")
                counts = strings.value_counts()
                retained = sorted(counts[counts >= self.config.exact_min_frequency].index.tolist())
                self.exact_maps_.append({value: index + 1 for index, value in enumerate(retained)})
        self.cardinalities_ = [len(mapping) + 1 for mapping in self.exact_maps_]
        return self

    def transform(self, frame):
        values64 = self.transform_.transform(self.row_.transform(frame))
        values = np.ascontiguousarray(values64, dtype=np.float32)
        base_logits = np.asarray(self.base_.decision_function(values64), dtype=np.float32)
        if self.exact_maps_:
            exact = np.column_stack([
                frame[column].astype("string").fillna("__MISSING__").map(mapping).fillna(0).to_numpy(dtype=np.int64)
                for column, mapping in zip(CONTINUOUS_COLUMNS, self.exact_maps_)
            ])
        else:
            exact = np.zeros((len(frame), 0), dtype=np.int64)
        if not np.isfinite(values).all() or not np.isfinite(base_logits).all():
            raise ValueError("Non-finite transformed neural inputs")
        return (torch.from_numpy(values), torch.from_numpy(base_logits).reshape(-1, 1),
                torch.from_numpy(np.ascontiguousarray(exact)))


class ResidualBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.branch = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, values):
        return values + self.branch(values)


class ResidualSplineNetwork(nn.Module):
    def __init__(self, input_dim, cardinalities, config):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(size, config.embedding_dim, padding_idx=0)
                                        for size in cardinalities])
        for embedding in self.embeddings:
            nn.init.normal_(embedding.weight, std=.02)
            with torch.no_grad():
                embedding.weight[0].zero_()
        expanded = input_dim + len(cardinalities) * config.embedding_dim
        self.network = nn.Sequential(nn.Linear(expanded, config.hidden_dim), nn.SiLU(),
            nn.Dropout(config.dropout), *[ResidualBlock(config.hidden_dim, config.dropout)
                                        for _ in range(config.blocks)],
            nn.LayerNorm(config.hidden_dim), nn.Linear(config.hidden_dim, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, values, base_logits, exact):
        if self.embeddings:
            embedded = [embedding(exact[:, index]) for index, embedding in enumerate(self.embeddings)]
            values = torch.cat([values, *embedded], dim=1)
        return base_logits + self.network(values)


def _predict(model, tensors, batch_size=16384):
    model.eval()
    with torch.inference_mode():
        result = [torch.sigmoid(model(*[value[start:start + batch_size] for value in tensors])).ravel().numpy()
                  for start in range(0, len(tensors[0]), batch_size)]
    return np.concatenate(result)


def _train(frame, labels, config, epochs, stop=None):
    torch.set_num_threads(config.n_jobs)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    prep_started = time.perf_counter()
    preprocessor = V2Preprocessor(config).fit(frame, labels)
    tensors = preprocessor.transform(frame)
    targets = torch.from_numpy(np.asarray(labels, dtype=np.float32)).reshape(-1, 1)
    stopping = preprocessor.transform(stop[0]) if stop else None
    model = ResidualSplineNetwork(preprocessor.input_dim_, preprocessor.cardinalities_, config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    history, best_state, best_epoch = [], None, 0
    best_auc = -np.inf
    initial_auc = float(roc_auc_score(stop[1], _predict(model, stopping))) if stop else None
    print(f"Preprocessor ready: {time.perf_counter() - prep_started:.2f}s; "
          f"width={preprocessor.input_dim_}, exact_sizes={preprocessor.cardinalities_}, "
          f"base_inner_auc={initial_auc}", flush=True)
    # Epoch zero is a valid additive model.  Keeping it prevents returning an
    # inferior neural branch merely because a neural experiment was requested.
    if stop:
        best_auc = initial_auc
        best_state = copy.deepcopy(model.state_dict())
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = torch.randperm(len(frame))
        total, total_bce = 0., 0.
        for start in range(0, len(order), config.batch_size):
            indices = order[start:start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            bce = criterion(model(*[value[indices] for value in tensors]), targets[indices])
            loss = bce
            if config.embedding_l2 and model.embeddings:
                loss = loss + config.embedding_l2 * sum(embedding.weight.square().sum()
                                                        for embedding in model.embeddings)
            if config.network_l2:
                loss = loss + config.network_l2 * sum(parameter.square().sum()
                                                      for parameter in model.network.parameters())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.)
            optimizer.step()
            total += loss.detach().item() * len(indices)
            total_bce += bce.detach().item() * len(indices)
        record = {"epoch": epoch, "training_bce": total_bce / len(frame),
                  "training_objective": total / len(frame),
                  "seconds": round(time.perf_counter() - started, 3)}
        if stop:
            auc = float(roc_auc_score(stop[1], _predict(model, stopping)))
            record["inner_roc_auc"] = auc
            if auc > best_auc + config.min_delta:
                best_auc, best_epoch = auc, epoch
                best_state = copy.deepcopy(model.state_dict())
            print(f"inner epoch {epoch}: AUC={auc:.7f}; BCE={record['training_bce']:.6f}", flush=True)
        else:
            best_epoch = epoch
            print(f"refit epoch {epoch}/{epochs}: BCE={record['training_bce']:.6f}", flush=True)
        history.append(record)
        if stop and epoch - best_epoch >= config.patience:
            break
    if stop:
        model.load_state_dict(best_state)
    model.eval()
    return preprocessor, model, {"best_epoch": best_epoch, "epochs_observed": len(history),
        "history": history, "base_inner_auc": initial_auc, "best_inner_auc": best_auc if stop else None,
        "base_iterations": preprocessor.base_.n_iter_.tolist(), "input_dim": preprocessor.input_dim_,
        "exact_cardinalities": preprocessor.cardinalities_}


@dataclass
class FittedNeuralV2:
    preprocessor: V2Preprocessor
    network: nn.Module
    config: NeuralV2Config
    fit_info: dict

    def predict_proba(self, frame):
        return _predict(self.network, self.preprocessor.transform(frame))


def fit_fixed(frame, labels, config, epochs):
    preprocessor, network, info = _train(frame, labels, config, epochs)
    info.update(training_rows=len(frame), refit=True)
    return FittedNeuralV2(preprocessor, network, config, info)


def fit_model(frame, labels, config=None):
    config = config or NeuralV2Config()
    started = time.perf_counter()
    labels = np.asarray(labels, dtype=np.int8)
    fitting, stopping = train_test_split(np.arange(len(frame)), test_size=config.inner_stop_size,
        stratify=labels, random_state=config.seed + 2)
    _, _, selected = _train(frame.iloc[fitting], labels[fitting], config, config.max_epochs,
        stop=(frame.iloc[stopping], labels[stopping]))
    fitted = fit_fixed(frame, labels, config, selected["best_epoch"])
    fitted.fit_info.update(config=asdict(config), inner_training_rows=len(fitting),
        inner_stopping_rows=len(stopping), inner_selection=selected,
        actual_epochs=selected["best_epoch"], seconds=round(time.perf_counter() - started, 3))
    return fitted
