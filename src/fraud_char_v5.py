"""Independent numeric-character classifier with fold-local preprocessing.

Mechanism reference: akmalkhaniub/kaggle-playground-s6e11-fraud,
build_s6e11_gpu_cnn.py. This implementation is written independently: shared
position-aware character convolutions, field attention, and optional GLM offset.
No third-party predictions, pretrained weights, or upstream implementation are
loaded. Input numeric CSV strings are retained verbatim.
"""
from __future__ import annotations
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
import math
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from fraud_digit import NUMERIC, CATEGORICAL, FLAGS, CONTINUOUS, DigitGLM, _frame

CHARACTERS = "0123456789.-+eE"
CHAR_CODES = {c: i + 2 for i, c in enumerate(CHARACTERS)}


def read_character_frame(path):
    return pd.read_csv(path, dtype={c: str for c in NUMERIC})


class CharacterPreprocessor:
    def __init__(self, length=20):
        self.length = length

    def _numeric(self, frame):
        data = frame[NUMERIC].astype("float64").to_numpy()
        for col in CONTINUOUS:
            j = NUMERIC.index(col)
            data[:, j] = np.sign(data[:, j]) * np.log1p(np.abs(data[:, j]))
        if not np.isfinite(data).all():
            raise ValueError("Numeric inputs must be finite")
        return data

    def fit(self, frame):
        numeric = self._numeric(frame)
        self.center_ = np.median(numeric, axis=0)
        self.scale_ = np.maximum(np.quantile(numeric, .75, axis=0) - np.quantile(numeric, .25, axis=0), 1.)
        self.categories_ = {c: pd.Index(sorted(frame[c].astype(str).unique())) for c in CATEGORICAL}
        return self

    def transform(self, frame):
        characters = np.zeros((len(frame), len(NUMERIC), self.length), dtype="uint8")
        for j, col in enumerate(NUMERIC):
            if not all(isinstance(v, str) for v in frame[col].head(8)):
                raise TypeError("Preserve original numeric text: use read_character_frame(csv_path)")
            codes, values = pd.factorize(frame[col], sort=False)
            table = np.zeros((len(values), self.length), dtype="uint8")
            for k, value in enumerate(values):
                if len(value) > self.length:
                    raise ValueError("Numeric text exceeds fixed character length")
                table[k, :len(value)] = [CHAR_CODES.get(ch, 1) for ch in value]
            characters[:, j] = table[codes]
        numeric = np.clip((self._numeric(frame)-self.center_) / self.scale_, -8, 8).astype("float32")
        cats = np.column_stack([self.categories_[c].get_indexer(frame[c].astype(str)) + 1 for c in CATEGORICAL]).astype("int64")
        flags = _frame(frame)[FLAGS].to_numpy(dtype="float32")
        return characters, numeric, cats, flags


class CharacterNetwork(nn.Module):
    def __init__(self, cardinalities, length=20, width=64):
        super().__init__()
        self.character = nn.Embedding(len(CHAR_CODES)+2, 16, padding_idx=0)
        self.position = nn.Parameter(torch.randn(length, 16)*.015)
        self.local = nn.Sequential(nn.Conv1d(16, 32, 3, padding=1), nn.GELU(),
                                   nn.Conv1d(32, 32, 3, padding=2, dilation=2), nn.GELU())
        self.field_identity = nn.Parameter(torch.randn(len(NUMERIC), 8)*.02)
        self.field_projection = nn.Sequential(nn.Linear(64+1+1+8, width), nn.LayerNorm(width), nn.GELU())
        layer = nn.TransformerEncoderLayer(width, 4, width*2, dropout=.1, activation="gelu", batch_first=True, norm_first=True)
        self.attention = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.categories = nn.ModuleList([nn.Embedding(n+1, 8, padding_idx=0) for n in cardinalities])
        head_size = 2*width + len(CATEGORICAL)*8 + len(NUMERIC)+len(FLAGS)
        self.head = nn.Sequential(nn.LayerNorm(head_size), nn.Linear(head_size, 192), nn.SiLU(), nn.Dropout(.15),
                                  nn.Linear(192, 96), nn.SiLU(), nn.Dropout(.1), nn.Linear(96, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, chars, numeric, categories, flags):
        n, fields, length = chars.shape
        embedded = (self.character(chars.long()) + self.position) * (chars != 0).unsqueeze(-1)
        encoded = self.local(embedded.reshape(n*fields, length, 16).transpose(1, 2))
        pooled = torch.cat([encoded.mean(-1), encoded.amax(-1)], dim=-1).reshape(n, fields, 64)
        lengths = (chars != 0).sum(-1, keepdim=True).to(numeric.dtype)/length
        identities = self.field_identity.unsqueeze(0).expand(n, -1, -1)
        tokens = self.field_projection(torch.cat([pooled, numeric.unsqueeze(-1), lengths, identities], dim=-1))
        attended = self.attention(tokens)
        categorical = torch.cat([emb(categories[:, i]) for i, emb in enumerate(self.categories)], dim=-1)
        combined = torch.cat([attended.mean(1), attended.amax(1), categorical, numeric, flags], dim=-1)
        return self.head(combined).squeeze(-1)


@dataclass
class CharacterConfig:
    max_epochs: int = 12
    patience: int = 4
    batch_size: int = 2048
    prediction_batch: int = 4096
    learning_rate: float = .001
    weight_decay: float = .0001
    ema_decay: float = .995
    seed: int = 42
    n_jobs: int = 8
    length: int = 20
    device: str = "cuda:0"


def _tensors(arrays, device):
    return [torch.as_tensor(a, device=device) for a in arrays]


def _scores(network, arrays, offset, batch_size, device):
    network.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(offset), batch_size):
            batch = [a[start:start+batch_size] for a in arrays]
            with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
                logits = network(*batch).float() + offset[start:start+batch_size]
            outputs.append(logits.cpu().numpy())
    return np.concatenate(outputs)


def _train(preprocessor, arrays, labels, offset, config, epochs, stopping=None):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.set_num_threads(config.n_jobs)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA not visible; run authorized training outside restricted sandbox")
    torch.set_float32_matmul_precision("high")
    network = CharacterNetwork([len(preprocessor.categories_[c]) for c in CATEGORICAL], config.length).to(device)
    ema = deepcopy(network).eval()
    optimizer = torch.optim.AdamW(network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    # Keep the same epoch-based horizon for inner training and selected-epoch refit.
    steps = math.ceil(len(labels)/config.batch_size)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs*steps, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    tensors = _tensors(arrays, device)
    target = torch.as_tensor(labels, dtype=torch.float32, device=device)
    initial = torch.as_tensor(offset, dtype=torch.float32, device=device)
    baseline_auc = None
    if stopping is not None:
        valid_arrays, valid_y, valid_offset = stopping
        valid_tensors = _tensors(valid_arrays, device)
        valid_initial = torch.as_tensor(valid_offset, dtype=torch.float32, device=device)
        baseline_auc = float(roc_auc_score(valid_y, valid_offset))
    best = {"epoch": 0, "roc_auc": baseline_auc or .5, "use_ema": False}
    history = []
    for epoch in range(1, epochs+1):
        started = time.perf_counter()
        network.train()
        order = torch.randperm(len(labels), device=device)
        loss_sum = 0.
        for start in range(0, len(labels), config.batch_size):
            rows = order[start:start+config.batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else nullcontext():
                logits = network(*[a[rows] for a in tensors]).float() + initial[rows]
                loss = F.binary_cross_entropy_with_logits(logits, target[rows])
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(network.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            with torch.no_grad():
                for averaged, current in zip(ema.parameters(), network.parameters()):
                    averaged.lerp_(current, 1-config.ema_decay)
            loss_sum += float(loss.detach())*len(rows)
        record = {"epoch": epoch, "training_loss": loss_sum/len(labels)}
        if stopping is not None:
            for tag, candidate in (("live", network), ("ema", ema)):
                p = _scores(candidate, valid_tensors, valid_initial, config.prediction_batch, device)
                auc = float(roc_auc_score(valid_y, p))
                record[tag+"_auc"] = auc
                if auc > best["roc_auc"]+2e-5:
                    best = {"epoch": epoch, "roc_auc": auc, "use_ema": tag == "ema"}
        record["seconds"] = time.perf_counter()-started
        history.append(record)
        print(record, flush=True)
        if stopping is not None and epoch-best["epoch"] >= config.patience:
            break
    chosen = ema if stopping is None and config._use_ema else network
    state = {name: value.detach().cpu().clone() for name, value in chosen.state_dict().items()}
    del tensors, network, ema, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return state, history, best


@dataclass
class FittedCharacterModel:
    preprocessor: CharacterPreprocessor
    state: dict
    config: CharacterConfig
    base: object
    prior_logit: float
    fit_info_: dict

    def decision_function(self, frame):
        if self.fit_info_["selected_epochs"] == 0 and self.base is not None:
            return self.base.decision_function(frame)
        device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        network = CharacterNetwork([len(self.preprocessor.categories_[c]) for c in CATEGORICAL], self.config.length)
        network.load_state_dict(self.state)
        network.to(device)
        arrays = _tensors(self.preprocessor.transform(frame), device)
        offset = (self.base.decision_function(frame) if self.base is not None else np.full(len(frame), self.prior_logit))
        offset_tensor = torch.as_tensor(offset, dtype=torch.float32, device=device)
        result = _scores(network, arrays, offset_tensor, self.config.prediction_batch, device)
        del network, arrays
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return result

    def predict_proba(self, frame):
        p = expit(self.decision_function(frame))
        return np.column_stack([1-p, p])


def fit_character_model(frame, labels, config, base=None, base_params=None):
    labels = np.asarray(labels, dtype="int8")
    fit, stop = train_test_split(np.arange(len(labels)), test_size=.15, stratify=labels, random_state=59)
    preprocessor = CharacterPreprocessor(config.length).fit(frame.iloc[fit])
    prior = float(logit(labels[fit].mean()))
    start = time.perf_counter()
    if base is not None:
        with threadpool_limits(limits=config.n_jobs):
            inner_base = DigitGLM(**{**(base_params or {}), "n_jobs": config.n_jobs}).fit(frame.iloc[fit], labels[fit])
            inner_offset = inner_base.training_logits_.copy()
            stopping_offset = inner_base.decision_function(frame.iloc[stop])
        del inner_base
    else:
        inner_offset = np.full(len(fit), prior)
        stopping_offset = np.full(len(stop), prior)
    _, history, best = _train(preprocessor, preprocessor.transform(frame.iloc[fit]), labels[fit], inner_offset,
                              config, config.max_epochs,
                              (preprocessor.transform(frame.iloc[stop]), labels[stop], stopping_offset))
    print("FIXED REFIT", best, flush=True)
    preprocessor = CharacterPreprocessor(config.length).fit(frame)
    prior = float(logit(labels.mean()))
    config._use_ema = best["use_ema"]
    if base is not None:
        if not hasattr(base, "training_logits_"):
            base.restore_training_cache(frame, labels)
        full_offset = base.training_logits_.copy()
    else:
        full_offset = np.full(len(labels), prior)
    state, refit_history, _ = _train(preprocessor, preprocessor.transform(frame), labels, full_offset,
                                     config, best["epoch"])
    info = {"rows": len(frame), "inner_fit_rows": len(fit), "inner_stopping_rows": len(stop),
            "selected_epochs": best["epoch"], "selected_ema": best["use_ema"], "inner_best_auc": best["roc_auc"],
            "inner_history": history, "refit_history": refit_history, "seconds": time.perf_counter()-start,
            "external_predictions_or_weights_used": False, "preprocessing_fit_only": True,
            "raw_numeric_csv_strings_preserved": True, "glm_offset": base is not None,
            "stopping_preprocessing_independent_of_full_fit_glm": True, "device": config.device,
            "device_name": torch.cuda.get_device_name(torch.device(config.device))}
    return FittedCharacterModel(preprocessor, state, config, base, prior, info)
