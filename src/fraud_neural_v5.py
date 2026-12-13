"""Representative RealMLP on raw numbers and learned integer/decimal categories.

Method sources: pytabkit's original RealMLP backend, and the independently
trained embedded-value route described in kabartay/playground-series-s6e11 D23.
All category vocabularies and optional target encodings are fitted inside each
training boundary; no public predictions, checkpoints, or outside rows enter.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from fraud_digit import CATEGORICAL, DIGIT_COLUMNS, FLAGS, NUMERIC, _frame
from fraud_encoding_v4 import EncodingV4GLM


@dataclass
class NeuralV5Config:
    feature_mode: str = "raw"
    hidden_width: int | None = None
    n_hidden_layers: int = 3
    n_ens: int = 8
    n_epochs: int = 3
    batch_size: int = 288
    learning_rate: float = .073
    p_drop: float = .05
    weight_decay: float = .038
    inner_stop_size: float = .15
    seed: int = 42
    n_jobs: int = 8
    device: str = "cuda:0"


def make_native_config(config):
    from pytabkit.models.sklearn.default_params import DefaultParams
    # Exact source parameters: kabartay jobs/r12c.txt/r12d.txt (MIT).
    parameters = dict(DefaultParams.RealMLP_TD_CLASS)
    parameters.update(n_ens=config.n_ens, n_epochs=config.n_epochs,
        batch_size=config.batch_size, use_early_stopping=False,
        val_metric_name="1-auc_ovr", lr=config.learning_rate, wd=config.weight_decay,
        sq_mom=.988, lr_sched="flat_anneal", wd_sched="cos_log_15",
        first_layer_lr_factor=.25, embedding_size=5, max_one_hot_cat_size=16,
        hidden_sizes=[512, 256, 128] if config.hidden_width is None else [config.hidden_width] * config.n_hidden_layers,
        act="silu", p_drop=config.p_drop, p_drop_sched="pow5", plr_hidden_1=16,
        plr_hidden_2=8, plr_act_name="gelu", plr_lr_factor=.1151,
        plr_sigma=.75, ls_eps=.01, ls_eps_sched="sqrt_cos", add_front_scale=False,
        bias_init_mode="neg-uniform-dynamic-2",
        tfms=["one_hot", "median_center", "robust_scale", "smooth_clip", "embedding", "l2_normalize"],
        use_gpu=config.device != "cpu", predict_batch_size=4096, verbosity=2)
    return parameters


class DigitEmbeddingInput:
    """Raw numbers plus train-vocabulary categories for integer and cent parts."""
    def __init__(self, feature_mode="raw", n_jobs=8):
        self.feature_mode, self.n_jobs = feature_mode, n_jobs

    @staticmethod
    def _raw_arrays(frame):
        data = _frame(frame)
        decimals = {c: np.rint((data[c].to_numpy() % 1.) * 100).astype("int64")
                    for c in DIGIT_COLUMNS}
        numeric = np.column_stack([data[NUMERIC + FLAGS].to_numpy(dtype="float32"),
                                  *[decimals[c].astype("float32") / 100 for c in DIGIT_COLUMNS]])
        keys = {f"raw_{c}": data[c].astype(str).to_numpy() for c in CATEGORICAL}
        keys.update({f"integer_{c}": np.floor(data[c]).to_numpy(dtype="int64") for c in NUMERIC})
        keys.update({f"decimal_{c}": decimals[c] for c in DIGIT_COLUMNS})
        return numeric, keys

    def fit(self, frame, y=None, base=None):
        if self.feature_mode not in {"raw", "glm", "te20_glm"}:
            raise ValueError(self.feature_mode)
        numeric, keys = self._raw_arrays(frame)
        self.vocabularies_ = {name: pd.Index(pd.unique(values)) for name, values in keys.items()}
        self.cat_sizes_ = [len(vocab) + 1 for vocab in self.vocabularies_.values()]
        self.base_ = None
        self.te_columns_ = []
        if self.feature_mode != "raw":
            self.base_ = base or EncodingV4GLM(mode="scale", smooths=(5., 20., 100.),
                splines=8, key_counts=True, te_cv=3, C=.01, n_jobs=self.n_jobs).fit(frame, y)
            if not hasattr(self.base_, "training_features_"):
                self.base_.restore_training_cache(frame, y)
            if len(self.base_.training_features_) != len(frame):
                raise ValueError("The GLM cache must contain precisely the supplied training rows")
            if self.feature_mode == "te20_glm":
                self.te_columns_ = [name for name in self.base_.te_columns_ if name.startswith("te_m20_")]
        self.n_numeric_ = numeric.shape[1] + len(self.te_columns_) + int(self.base_ is not None)
        return self

    def transform(self, frame, *, training=False):
        numeric, keys = self._raw_arrays(frame)
        categories = np.column_stack([vocab.get_indexer(keys[name]) + 1
                                      for name, vocab in self.vocabularies_.items()]).astype("int64")
        if self.base_ is not None:
            features = self.base_.training_features_ if training else self.base_.transform_features(frame)
            if len(features) != len(frame):
                raise ValueError("Training TE cache length mismatch")
            if self.te_columns_:
                rates = np.clip(features[self.te_columns_].to_numpy(dtype="float64"), 1e-5, 1-1e-5)
                numeric = np.column_stack([numeric, np.log(rates / (1-rates))])
            if training:
                logits = self.base_.training_logits_
            else:
                design = self.base_.scaler_.transform(self.base_._design(features))
                logits = self.base_.logistic_.decision_function(design)
            numeric = np.column_stack([numeric, logits])
        numeric = np.ascontiguousarray(numeric, dtype="float32")
        if not np.isfinite(numeric).all() or not (categories >= 0).all():
            raise ValueError("Invalid network inputs")
        return numeric, np.ascontiguousarray(categories)


class TimingLogger:
    """Duck-typed pytabkit logger, recording elapsed time at real epoch logs."""
    def __init__(self):
        self.verbosity_level = 2
        self.history = []
        self.previous = time.perf_counter()

    def get_verbosity_level(self):
        return self.verbosity_level

    def force_log(self, content):
        print(content, flush=True)

    def log(self, verbosity, content):
        if verbosity <= self.verbosity_level:
            self.force_log(content)
        if content.startswith("Epoch "):
            now = time.perf_counter()
            self.history.append({"epoch": len(self.history) + 1,
                "inner_roc_auc": 1. - float(content.split(" = ")[-1]),
                "epoch_seconds_including_initial_preprocessing": now - self.previous,
                "original_log": content})
            self.previous = now


def dict_dataset(values, y=None, cat_sizes=None):
    from pytabkit.models.data.data import DictDataset, TensorInfo
    numeric, categorical = values
    sizes = cat_sizes if cat_sizes is not None else [int(categorical[:, i].max()) + 1 for i in range(categorical.shape[1])]
    tensors = {"x_cont": torch.from_numpy(numeric), "x_cat": torch.from_numpy(categorical)}
    information = {"x_cont": TensorInfo(feat_shape=[numeric.shape[1]]),
                   "x_cat": TensorInfo(cat_sizes=sizes)}
    if y is not None:
        tensors["y"] = torch.from_numpy(np.asarray(y, dtype="int64")).reshape(-1, 1)
        information["y"] = TensorInfo(cat_sizes=[2])
    return DictDataset(tensors=tensors, tensor_infos=information)


def native_fit(config, train_values, y, stop_values=None, stop_y=None,
               stop_epochs=None, refit_from=None):
    """Use the original RealMLP backend with explicit train-only tensor metadata."""
    from pytabkit.models.alg_interfaces.nn_interfaces import NNAlgInterface
    from pytabkit.models.alg_interfaces.base import SplitIdxs, InterfaceResources
    torch.set_num_threads(config.n_jobs)
    parameters = make_native_config(config)
    train_num, train_cat = train_values
    cat_sizes = [int(train_cat[:, i].max()) + 1 for i in range(train_cat.shape[1])]
    if stop_values is not None:
        numeric = np.vstack([train_num, stop_values[0]])
        categorical = np.vstack([train_cat, stop_values[1]])
        labels = np.concatenate([y, stop_y])
        val_idxs = torch.arange(len(y), len(labels)).reshape(1, -1)
    else:
        numeric, categorical, labels = train_num, train_cat, y
        val_idxs = None
    begun = time.perf_counter()
    logger = TimingLogger()
    if refit_from is not None:
        algorithm = refit_from.get_refit_interface(n_refit=1, fit_params=refit_from.fit_params)
    else:
        algorithm = NNAlgInterface(**parameters)
    dataset = dict_dataset((numeric, categorical), labels, cat_sizes)
    splits = SplitIdxs(torch.arange(len(y)).reshape(1, -1), val_idxs, None,
                       config.seed, [config.seed], 0)
    gpu_devices = [] if config.device == "cpu" else [config.device]
    algorithm.fit(dataset, [splits], InterfaceResources(config.n_jobs, gpu_devices),
                  logger, [None], "RealMLP_original_emb_v5")
    return algorithm, {"official_fit_info": algorithm.fit_params, "history": logger.history,
                      "seconds": time.perf_counter() - begun,
                      "native_config": parameters,
                      "numeric_columns": train_num.shape[1], "category_sizes": cat_sizes}


@dataclass
class FittedNeuralV5:
    preprocessor: object
    algorithm: object
    fit_info: dict

    def __getstate__(self):
        # The original training hyperparameter manager retains local schedule
        # functions.  Standard pickle cannot encode those functions; dill can.
        import dill
        result = self.__dict__.copy()
        result["algorithm_bytes"] = dill.dumps(result.pop("algorithm"))
        return result

    def __setstate__(self, state):
        import dill
        state["algorithm"] = dill.loads(state.pop("algorithm_bytes"))
        self.__dict__.update(state)

    def predict_proba(self, frame):
        values = self.preprocessor.transform(frame)
        dataset = dict_dataset(values, cat_sizes=self.preprocessor.cat_sizes_)
        logits = self.algorithm.predict(dataset)[0]
        return torch.softmax(logits, dim=-1).numpy()

    def to(self, device):
        self.algorithm.to(device)
        return self


def fit_realmlp_v5(frame, y, config=None, full_base=None):
    config = config or NeuralV5Config()
    y = np.asarray(y, dtype="int8")
    inner_fit, inner_stop = train_test_split(np.arange(len(y)), test_size=config.inner_stop_size,
                                            stratify=y, random_state=config.seed + 17)
    inner_prep = DigitEmbeddingInput(config.feature_mode, config.n_jobs).fit(frame.iloc[inner_fit], y[inner_fit])
    inner_arrays = inner_prep.transform(frame.iloc[inner_fit], training=True)
    stop_arrays = inner_prep.transform(frame.iloc[inner_stop])
    inner_algorithm, inner_info = native_fit(config, inner_arrays, y[inner_fit], stop_arrays, y[inner_stop])
    epochs = int(inner_info["official_fit_info"][0]["stop_epoch"]["1-auc_ovr"])
    print("FIXED FULL REFIT epochs", epochs, flush=True)
    full_prep = DigitEmbeddingInput(config.feature_mode, config.n_jobs).fit(frame, y, base=full_base)
    full_arrays = full_prep.transform(frame, training=True)
    algorithm, full_info = native_fit(config, full_arrays, y, refit_from=inner_algorithm)
    info = {"config": asdict(config), "inner": inner_info, "full_fit": full_info,
            "selected_epochs": epochs, "full_fit_rows": len(y),
            "train_te_crossfit_if_used": config.feature_mode != "raw",
            "inner_preprocessor_fits_inner_train_only": True,
            "selection_labels_used_for_training": False,
            "official_backend": "pytabkit1.8 original NNAlgInterface, same backend as RealMLP_TD_Classifier",
            "input_reference": "https://github.com/kabartay/playground-series-s6e11/blob/7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b/docs/DESIGN.md#d23-our-own-realmlp"}
    # Inference does not need the training encodings or row-level logits.
    if full_prep.base_ is not None:
        full_prep.base_ = copy.deepcopy(full_prep.base_)
        for attribute in ["training_features_", "training_logits_"]:
            if hasattr(full_prep.base_, attribute):
                delattr(full_prep.base_, attribute)
    # Retain fitted transforms/weights and remove training data-loader arrays.
    algorithm.model.train_dl = None
    algorithm.model.val_dl = None
    return FittedNeuralV5(full_prep, algorithm, info)


@dataclass
class TabMV5Config:
    feature_mode: str = "te20_glm"
    k: int = 32
    width: int = 512
    blocks: int = 3
    dropout: float = .1
    learning_rate: float = .002
    weight_decay: float = 0.
    batch_size: int = 512
    max_epochs: int = 25
    patience: int = 5
    inner_stop_size: float = .15
    seed: int = 42
    n_jobs: int = 8
    device: str = "cuda:0"


def _tabm_model(n_numeric, cat_sizes, config):
    from pytabkit.models.nn_models.tabm import Model
    return Model(n_num_features=n_numeric, cat_cardinalities=cat_sizes,
        n_classes=2, backbone={"type": "MLP", "n_blocks": config.blocks,
                              "d_block": config.width, "dropout": config.dropout},
        bins=None, num_embeddings=None, arch_type="tabm", k=config.k,
        share_training_batches=False)


def _tabm_predict(network, numeric, categorical, device, batch_size=1024):
    network.eval()
    results = []
    with torch.inference_mode():
        for start in range(0, len(numeric), batch_size):
            result = network(numeric[start:start + batch_size].to(device),
                             categorical[start:start + batch_size].to(device))
            results.append(result.float().softmax(-1).mean(1).cpu().numpy())
    return np.concatenate(results)


def _fit_tabm_stage(preprocessor, frame, y, config, *, stop=None, epochs=None):
    from pytabkit.models.nn_models.models import PreprocessingFactory
    from pytabkit.models.nn_models.tabm import make_parameter_groups
    torch.set_num_threads(config.n_jobs)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    numeric, all_categories = preprocessor.transform(frame, training=True)
    # TabM uses one-hot categoricals. Keep the five actual transaction fields;
    # integer/decimal-category embeddings belong to the RealMLP comparison.
    values = (numeric, all_categories[:, :len(CATEGORICAL)].copy())
    sizes = preprocessor.cat_sizes_[:len(CATEGORICAL)]
    dataset = dict_dataset(values, y, sizes)
    fitter = PreprocessingFactory(tfms=["quantile_tabr"]).create(dataset.tensor_infos)
    transform, transformed = fitter.fit_transform(dataset)
    mask = ~torch.all(transformed.tensors["x_cont"] == transformed.tensors["x_cont"][0:1], dim=0)
    x = transformed.tensors["x_cont"][:, mask].to(config.device)
    cats = transformed.tensors["x_cat"].to(config.device)
    target = torch.from_numpy(np.asarray(y, dtype="int64")).to(config.device)
    network = _tabm_model(x.shape[1], sizes, config).to(config.device)
    optimizer = torch.optim.AdamW(make_parameter_groups(network), lr=config.learning_rate,
                                   weight_decay=config.weight_decay)
    if stop is not None:
        stop_numeric, stop_cats = preprocessor.transform(stop[0])
        stop_ds = transform(dict_dataset((stop_numeric, stop_cats[:, :len(CATEGORICAL)].copy()),
                                        cat_sizes=sizes))
        validation = (stop_ds.tensors["x_cont"][:, mask], stop_ds.tensors["x_cat"])
    history, best_auc, best_epoch, best_state = [], -np.inf, 0, None
    maximum = config.max_epochs if epochs is None else epochs
    amp = config.device != "cpu" and torch.cuda.is_bf16_supported()
    for epoch in range(1, maximum + 1):
        begun = time.perf_counter()
        network.train()
        permutations = torch.rand((config.k, len(y)), device=config.device).argsort(1)
        total, count = 0., 0
        for group in permutations.split(config.batch_size, dim=1):
            indices = group.transpose(0, 1).reshape(-1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda" if config.device != "cpu" else "cpu", dtype=torch.bfloat16, enabled=amp):
                logits = network(x[indices], cats[indices]).float()
                loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target[indices])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
            count += len(indices)
        record = {"epoch": epoch, "training_cross_entropy": total / count,
                  "epoch_seconds": time.perf_counter() - begun}
        if stop is not None:
            p = _tabm_predict(network, *validation, config.device)[:, 1]
            auc = float(roc_auc_score(stop[1], p))
            record["inner_roc_auc"] = auc
            if auc > best_auc + .00001:
                best_auc, best_epoch = auc, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
        history.append(record)
        print("TABM", record, flush=True)
        if stop is not None and epoch - best_epoch >= config.patience:
            break
    if stop is not None:
        network.load_state_dict(best_state)
    return network, transform, mask, {"history": history,
        "selected_epochs": best_epoch if stop is not None else epochs,
        "inner_best_auc": best_auc if stop is not None else None,
        "amp_bfloat16": amp, "numeric_columns": int(mask.sum()),
        "cat_sizes": sizes, "quantile_transform_fits_training_rows_only": True}


@dataclass
class FittedTabMV5:
    preprocessor: object
    transform: object
    mask: object
    config: object
    state: dict
    fit_info: dict
    _network: object = None

    def __getstate__(self):
        import dill
        result = self.__dict__.copy()
        result["_network"] = None
        result["transform_bytes"] = dill.dumps(result.pop("transform"))
        return result

    def __setstate__(self, state):
        import dill
        state["transform"] = dill.loads(state.pop("transform_bytes"))
        self.__dict__.update(state)

    def predict_proba(self, frame):
        if self._network is None:
            self._network = _tabm_model(int(self.mask.sum()), self.preprocessor.cat_sizes_[:len(CATEGORICAL)], self.config)
            self._network.load_state_dict(self.state)
        device = next(self._network.parameters()).device
        numeric, cats = self.preprocessor.transform(frame)
        dataset = self.transform(dict_dataset((numeric, cats[:, :len(CATEGORICAL)].copy()),
            cat_sizes=self.preprocessor.cat_sizes_[:len(CATEGORICAL)]))
        return _tabm_predict(self._network, dataset.tensors["x_cont"][:, self.mask],
                            dataset.tensors["x_cat"], device)

    def to(self, device):
        if self._network is None:
            self._network = _tabm_model(int(self.mask.sum()), self.preprocessor.cat_sizes_[:len(CATEGORICAL)], self.config)
            self._network.load_state_dict(self.state)
        self._network.to(device)
        return self


def fit_tabm_v5(frame, y, config=None, full_base=None):
    """Official TabM core, 32 members, with strictly nested stopping and refit."""
    config = config or TabMV5Config()
    y = np.asarray(y, dtype="int8")
    inner_fit, inner_stop = train_test_split(np.arange(len(y)), test_size=config.inner_stop_size,
                                            stratify=y, random_state=config.seed + 17)
    inner = DigitEmbeddingInput(config.feature_mode, config.n_jobs).fit(frame.iloc[inner_fit], y[inner_fit])
    _, _, _, inner_info = _fit_tabm_stage(inner, frame.iloc[inner_fit], y[inner_fit], config,
                                         stop=(frame.iloc[inner_stop], y[inner_stop]))
    epochs = inner_info["selected_epochs"]
    full = DigitEmbeddingInput(config.feature_mode, config.n_jobs).fit(frame, y, base=full_base)
    network, transform, mask, full_info = _fit_tabm_stage(full, frame, y, config, epochs=epochs)
    if full.base_ is not None:
        full.base_ = copy.deepcopy(full.base_)
        for attribute in ["training_features_", "training_logits_"]:
            if hasattr(full.base_, attribute):
                delattr(full.base_, attribute)
    info = {"config": asdict(config), "inner": inner_info, "full_fit": full_info,
            "selected_epochs": epochs, "full_fit_rows": len(y),
            "train_te_crossfit_if_used": config.feature_mode != "raw",
            "inner_preprocessor_fits_inner_train_only": True,
            "official_backend": "pytabkit bundled yandex-research TabM Model, default tabm32/width512/3 blocks",
            "training_loop": "Independent per-member minibatches; AdamW; per-member cross-entropy; probability ensemble; inner AUC checkpoint then fixed epoch all-fit retrain",
            "architecture_url": "https://github.com/yandex-research/tabm"}
    state = {key: value.detach().cpu().clone() for key, value in network.state_dict().items()}
    return FittedTabMV5(full, transform, mask, config, state, info, network)
