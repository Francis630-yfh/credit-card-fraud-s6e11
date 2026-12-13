"""Digit-GLM offsets with small regularised neural interaction corrections.

Training arrays must come from DigitGLM.training_features_: its target encoder
cross-fits the labels.  transform_features(training_rows) is inference encoding
and must never be used to train the residual branch.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import time

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

from fraud_digit import DigitGLM


@dataclass
class NeuralV4Config:
    architecture: str = "mlp"
    objective: str = "bce"
    pairwise_weight: float = .1
    hidden: int = 64
    rank: int = 8
    dropout: float = .2
    learning_rate: float = .0005
    weight_decay: float = .05
    residual_penalty: float = .001
    batch_size: int = 4096
    max_epochs: int = 35
    patience: int = 6
    min_delta: float = .00002
    inner_stop_size: float = .15
    n_jobs: int = 8
    seed: int = 42


class ResidualNet(nn.Module):
    def __init__(self, dimension, config):
        super().__init__()
        self.architecture = config.architecture
        self.drop = nn.Dropout(config.dropout)
        if self.architecture == "lowrank":
            self.left = nn.Linear(dimension, config.rank, bias=False)
            self.right = nn.Linear(dimension, config.rank, bias=False)
            self.output = nn.Linear(config.rank, 1)
        elif self.architecture == "mlp":
            self.body = nn.Sequential(nn.Linear(dimension, config.hidden), nn.SiLU(),
                                      nn.Dropout(config.dropout),
                                      nn.Linear(config.hidden, config.hidden), nn.SiLU())
            self.output = nn.Linear(config.hidden, 1)
        else:
            raise ValueError(config.architecture)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, x):
        x = self.drop(x)
        if self.architecture == "lowrank":
            x = torch.tanh(self.left(x)) * torch.tanh(self.right(x))
        else:
            x = self.body(x)
        return self.output(x).ravel()


def training_arrays(base, frame, y):
    if not hasattr(base, "training_features_"):
        base.restore_training_cache(frame, y)
    if len(base.training_features_) != len(frame):
        raise ValueError("Crossfit training cache has the wrong row count")
    design = base.scaler_.transform(base._design(base.training_features_))
    x = np.ascontiguousarray(design, dtype=np.float32)
    offset = np.asarray(base.training_logits_, dtype=np.float32)
    if not np.isfinite(x).all() or not np.isfinite(offset).all():
        raise ValueError("Non-finite training arrays")
    return x, offset


def prediction_arrays(base, frame):
    features = base.transform_features(frame)
    design = base.scaler_.transform(base._design(features))
    offset = base.logistic_.decision_function(design)
    x = np.ascontiguousarray(design, dtype=np.float32)
    return x, np.asarray(offset, dtype=np.float32)


def neural_correction(model, values, batch_size=16384):
    model.eval()
    with torch.inference_mode():
        result = [model(torch.from_numpy(values[start:start + batch_size])).numpy()
                  for start in range(0, len(values), batch_size)]
    return np.concatenate(result)


def train_branch(arrays, y, config, epochs=None, stop=None):
    """Fit fixed epochs, or choose epochs solely using the supplied inner stop."""
    torch.set_num_threads(config.n_jobs)
    torch.manual_seed(config.seed)
    x, offset = (torch.from_numpy(value) for value in arrays)
    target = torch.from_numpy(np.asarray(y, dtype=np.float32))
    model = ResidualNet(x.shape[1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    baseline = float(roc_auc_score(stop[1], expit(stop[0][1]))) if stop else None
    best_auc, best_epoch = baseline, 0
    best_state = copy.deepcopy(model.state_dict())
    history = []
    for epoch in range(1, (config.max_epochs if epochs is None else epochs) + 1):
        begun = time.perf_counter()
        model.train()
        order = torch.randperm(len(x))
        total = 0.
        for start in range(0, len(x), config.batch_size):
            ix = order[start:start + config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            residual = model(x[ix])
            logits = offset[ix] + residual
            loss = criterion(logits, target[ix])
            if config.objective == "bce_ranking":
                positive = logits[target[ix] > .5]
                negative = logits[target[ix] < .5][:512]
                if len(positive) and len(negative):
                    pairwise = nn.functional.softplus(negative[None, :] - positive[:, None]).mean()
                    loss = loss + config.pairwise_weight * pairwise
            elif config.objective != "bce":
                raise ValueError(config.objective)
            loss = loss + config.residual_penalty * residual.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(ix)
        record = {"epoch": epoch, "loss": total / len(x), "seconds": time.perf_counter() - begun}
        if stop:
            correction = neural_correction(model, stop[0][0])
            auc = float(roc_auc_score(stop[1], expit(stop[0][1] + correction)))
            record["inner_auc"] = auc
            print(f"inner epoch {epoch}: auc={auc:.8f}, base={baseline:.8f}", flush=True)
            if auc > best_auc + config.min_delta:
                best_auc, best_epoch = auc, epoch
                best_state = copy.deepcopy(model.state_dict())
        else:
            print(f"refit epoch {epoch}: loss={record['loss']:.6f}", flush=True)
        history.append(record)
        if stop and epoch - best_epoch >= config.patience:
            break
    if stop:
        model.load_state_dict(best_state)
    return model, {"selected_epochs": best_epoch if stop else (epochs or 0),
                   "inner_baseline_auc": baseline, "inner_best_auc": best_auc,
                   "history": history}


@dataclass
class FittedNeuralV4:
    base: object
    network: object
    config: object
    fit_info: dict

    def decision_function(self, frame):
        values, offset = prediction_arrays(self.base, frame)
        return offset + neural_correction(self.network, values)

    def predict_proba(self, frame):
        p = expit(self.decision_function(frame))
        return np.column_stack([1 - p, p])


def fit_digit_neural(frame, y, config=None, base=None, base_params=None,
                     inner_prepared=None, full_prepared=None):
    """Fit a neural offset; internal validation always has a separately fit GLM.

    Cached prepared arrays may be passed by the development runner, whose cache
    binds exact fit IDs and labels.  Final CV should omit those arguments.
    """
    config = config or NeuralV4Config()
    y = np.asarray(y, dtype=np.int8)
    params = {"smooths": [20.], "splines": 8, "C": .01,
              "n_jobs": config.n_jobs, **(base_params or {})}
    if inner_prepared is None:
        fit, stop = train_test_split(np.arange(len(y)), test_size=config.inner_stop_size,
                                    stratify=y, random_state=config.seed + 17)
        inner = DigitGLM(**params).fit(frame.iloc[fit], y[fit])
        inner_prepared = (training_arrays(inner, frame.iloc[fit], y[fit]), y[fit],
                          prediction_arrays(inner, frame.iloc[stop]), y[stop])
    _, stop_info = train_branch(inner_prepared[0], inner_prepared[1], config,
                               stop=(inner_prepared[2], inner_prepared[3]))
    if base is None:
        base = DigitGLM(**params).fit(frame, y)
    arrays = full_prepared or training_arrays(base, frame, y)
    network, full_info = train_branch(arrays, y, config,
                                     epochs=stop_info["selected_epochs"])
    info = {"config": asdict(config), "early_stopping": stop_info,
            "full_fit": full_info, "full_fit_rows": len(y),
            "training_features_crossfit": True,
            "inner_validation_preprocessing_fit_on_inner_training_only": True}
    return FittedNeuralV4(base, network, config, info)


def load_official_realmlp():
    """Load the official standalone backend without unrelated optional imports.

    pytabkit's top-level package imports many benchmark integrations.  Its
    standalone RealMLP backend intentionally needs only numpy and torch.  A
    private namespace loads those unmodified installed files, while saved
    models store plain state_dict tensors so they do not pickle this namespace.
    """
    import importlib
    import importlib.util
    from pathlib import Path
    import sys
    import types
    spec = importlib.util.find_spec("pytabkit")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("pytabkit with models/realmlp is required")
    path = Path(next(iter(spec.submodule_search_locations))) / "models" / "realmlp"
    if not (path / "train.py").is_file():
        raise ImportError("Installed pytabkit lacks the official standalone RealMLP backend")
    name = "_fraud_official_realmlp"
    if name not in sys.modules:
        namespace = types.ModuleType(name)
        namespace.__path__ = [str(path)]
        sys.modules[name] = namespace
    return (importlib.import_module(name + ".model"),
            importlib.import_module(name + ".train"))


@dataclass
class FittedRealMLPV4:
    base: object
    config: dict
    state: dict
    dimension: int
    fit_info: dict
    _network: object = None

    def __getstate__(self):
        result = self.__dict__.copy()
        result["_network"] = None
        return result

    def predict_proba(self, frame):
        backend, training = load_official_realmlp()
        if self._network is None:
            self._network = backend.RealMLP(self.dimension, [], 2, 1,
                                            backend.RealMLPConfig(**self.config), True)
            self._network.load_state_dict(self.state)
        x, offset = prediction_arrays(self.base, frame)
        x = np.column_stack([x, offset]).astype("float32", copy=False)
        output = training.predict(self._network, torch.from_numpy(x),
                                  torch.empty((len(x), 0), dtype=torch.long))
        return output[0].exp().numpy()


def fit_official_realmlp(frame, y, *, base=None, inner_prepared=None, full_prepared=None,
                         base_params=None, n_jobs=8, n_epochs=32, early_stopping=True):
    """Official RealMLP classifier on the digit design and base-logit feature.

    Inner arrays use a distinct inner-training DigitGLM, rather than an inner
    split of a globally encoded matrix.  A runner may supply precisely bound
    caches.  Only validation cross-entropy controls the stopping epoch,
    following official AUC guidance.
    """
    from dataclasses import asdict
    y = np.asarray(y, dtype=np.int8)
    parameters = ({"smooths": [20.], "splines": 8, "C": .01,
                   "n_jobs": n_jobs, **(base_params or {})}
                  if base is None else base.get_params())
    if inner_prepared is None:
        fit, stop = train_test_split(np.arange(len(y)), test_size=.15,
                                     stratify=y, random_state=59)
        inner = DigitGLM(**parameters).fit(frame.iloc[fit], y[fit])
        inner_prepared = (training_arrays(inner, frame.iloc[fit], y[fit]), y[fit],
                          prediction_arrays(inner, frame.iloc[stop]), y[stop])
    if base is None:
        base = DigitGLM(**parameters).fit(frame, y)
    if full_prepared is None:
        full_prepared = training_arrays(base, frame, y)
    backend, training = load_official_realmlp()
    torch.set_num_threads(n_jobs)
    config = backend.RealMLPConfig(hidden_sizes=[64] * 3, n_epochs=n_epochs,
        num_emb_type="none",
        batch_size=4096, predict_batch_size=8192, n_ens=1, use_ls=False,
        val_metric_name="cross_entropy", use_early_stopping=early_stopping,
        early_stopping_additive_patience=6, early_stopping_multiplicative_patience=1,
        verbosity=2)
    train_arrays, train_y, stop_arrays, stop_y = inner_prepared
    train_x = np.column_stack(train_arrays).astype("float32", copy=False)
    stop_x = np.column_stack(stop_arrays).astype("float32", copy=False)
    combined = torch.from_numpy(np.vstack([train_x, stop_x]))
    labels = torch.from_numpy(np.concatenate([train_y, stop_y])).reshape(-1, 1)
    n_fit, n_all = len(train_y), len(labels)
    print("Official RealMLP: strictly inner-fitted TE inputs", tuple(combined.shape), flush=True)
    _, inner_info = training.fit(config, combined, torch.empty((n_all, 0), dtype=torch.long),
        [], labels, torch.arange(n_fit).reshape(1, -1),
        val_idxs=torch.arange(n_fit, n_all).reshape(1, -1), n_classes=2, seed=42)
    epochs = int(inner_info["best_epochs"][0][0])
    print("Official RealMLP: full refit epochs", epochs, flush=True)
    values = np.column_stack(full_prepared).astype("float32", copy=False)
    full_model, full_info = training.fit(config, torch.from_numpy(values),
        torch.empty((len(values), 0), dtype=torch.long), [],
        torch.from_numpy(np.asarray(y, dtype=np.int64)).reshape(-1, 1),
        torch.arange(len(values)).reshape(1, -1), n_classes=2,
        stop_epochs=[epochs], seed=42)
    info = {"official_implementation": "pytabkit.models.realmlp standalone",
            "method_url": "https://github.com/dholzmueller/pytabkit",
            "inner_info": inner_info, "full_info": full_info,
            "selected_epochs": epochs, "actual_refit_epochs": epochs,
            "full_fit_rows": len(y),
            "training_features_crossfit": True,
            "inner_validation_preprocessing_fit_on_inner_training_only": True,
            "offset_used_as_input_feature": True,
            "official_defaults_changed": {"hidden_sizes": [64,64,64],
                "num_emb_type": "none", "n_epochs": n_epochs,
                "batch_size": 4096, "early_stopping": early_stopping}}
    return FittedRealMLPV4(base, asdict(config), full_model.state_dict(),
                           values.shape[1], info, full_model)
