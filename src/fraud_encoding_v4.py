"""Additional fold-local digit encodings and internally cross-fitted hierarchies.

Candidate feature sets are fixed in advance. No validation labels select keys,
quantile edges, vocabulary, interactions, or smoothing parameters.

The scale-aware size/first-digit representation and shared-token posterior
method follow the MIT-licensed number_keys/_SharedTokens definitions in
https://github.com/rafaelbsdev/kaggle-slayer (Copyright 2026 Rafael Augusto Belo
Silva). Source, license and URL/SHA manifest are retained under
outputs/round4/references/slayer_source.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler, TargetEncoder
from threadpoolctl import threadpool_limits

from fraud_digit import DigitGLM, DigitKeyTransformer, _frame, NUMERIC, CATEGORICAL, FLAGS, RAW, DIGIT_COLUMNS


class EncodingV4Keys(DigitKeyTransformer):
    def __init__(self, mode="hierarchy", full_keys=True, joint=True):
        super().__init__(full_keys=full_keys, joint=joint)
        self.mode = mode

    def _keys(self, data):
        keys = super()._keys(data)
        if self.mode == "hierarchy":
            for col in DIGIT_COLUMNS:
                cents = np.rint(data[col].to_numpy() * 100).astype("int64")
                for level, divisor in (("tens", 1000), ("unit", 100), ("tenth", 10), ("exact", 1)):
                    keys[f"h_{col}_{level}"] = np.floor_divide(cents, divisor)
        elif self.mode == "chunks":
            for col in DIGIT_COLUMNS:
                cents = np.rint(data[col].to_numpy() * 100).astype("int64")
                significant = data[col].astype(str).str.replace(".", "", regex=False).str.lstrip("0-")
                keys[f"lead3_{col}"] = significant.str[:3].to_numpy()
                keys[f"last3_{col}"] = cents % 1000
                keys[f"last4_{col}"] = cents % 10000
                for power in (2, 3, 4):
                    keys[f"position{power}_{col}"] = (cents // (10 ** power)) % 10
        elif self.mode == "scale":
            for col in DIGIT_COLUMNS:
                hundredths = np.rint(np.abs(data[col].to_numpy(dtype="float64")) * 100)
                whole = np.floor(hundredths / 100)
                spare = np.floor(np.log10(np.where(whole > 0, whole, 1.0)))
                size = spare + 1
                keys[f"floor_{col}"] = whole.astype("int64")
                keys[f"tens_{col}"] = np.floor(whole / 10).astype("int64")
                keys[f"tenths_{col}"] = np.floor(hundredths / 10).astype("int64")
                keys[f"end_{col}"] = (hundredths % 100).astype("int64")
                keys[f"size_first_{col}"] = (size * 10 + np.floor(whole / 10.0 ** spare)).astype("int64")
                keys[f"size_first_two_{col}"] = (size * 100 + np.floor(whole / 10.0 ** np.maximum(spare - 1, 0))).astype("int64")
        elif self.mode in ("shared", "shared_tokens"):
            # Shared posterior features are added after standard TE. The
            # original fixed keys remain the control for this ablation.
            pass
        elif self.mode == "joints":
            for a, b in combinations(CATEGORICAL, 2):
                keys[f"v4joint_{a}_{b}"] = (data[a].astype(str) + "|" + data[b].astype(str)).to_numpy()
            for a, b in combinations(FLAGS, 2):
                keys[f"v4joint_{a}_{b}"] = (data[a].to_numpy() * 2 + data[b].to_numpy()).astype("int8")
            for category in CATEGORICAL:
                for numeric in DIGIT_COLUMNS:
                    # The parent fit() obtains these edges from fit rows only.
                    q = np.searchsorted(self.quantile_edges_[numeric], data[numeric].to_numpy(), side="right")
                    keys[f"v4joint_{category}_{numeric}"] = (data[category].astype(str) + "|" + pd.Series(q).astype(str)).to_numpy()
        else:
            raise ValueError(f"Unknown encoding mode {self.mode}")
        return keys

    def fit(self, X, y=None):
        # DigitKeyTransformer.fit creates its standard four quantile tables.
        # Add all six before its _keys() method runs for the fixed joint set.
        data = _frame(X)
        self.quantile_edges_ = {c: np.unique(np.quantile(data[c], np.arange(1, 10) / 10)) for c in DIGIT_COLUMNS}
        keys = self._keys(data)
        self.vocabularies_, self.counts_ = {}, {}
        for name, values in keys.items():
            codes, uniques = pd.factorize(values, sort=False)
            if name.startswith("exact_") and len(uniques) > len(data) // 2:
                continue
            self.vocabularies_[name] = pd.Index(uniques)
            self.counts_[name] = np.bincount(codes, minlength=len(uniques))
        self.feature_names_out_ = np.asarray(list(self.vocabularies_), dtype=object)
        self.n_features_in_ = len(RAW)
        return self


class HierarchicalTargetEncoder:
    """Empirical Bayes rates shrinking each numeric level to its coarser parent."""
    levels = ("tens", "unit", "tenth", "exact")

    def __init__(self, smooths=(200.0, 100.0, 30.0, 10.0), cv=5, random_state=42):
        self.smooths = smooths
        self.cv = cv
        self.random_state = random_state

    def fit(self, keys, y):
        labels = np.asarray(y, dtype="float64")
        self.prior_ = float(labels.mean())
        self.stats_ = {}
        for col in DIGIT_COLUMNS:
            for level in self.levels:
                name = f"h_{col}_{level}"
                codes = keys[name].to_numpy(dtype="int64")
                size = int(codes.max()) + 1
                self.stats_[name] = (np.bincount(codes, minlength=size), np.bincount(codes, weights=labels, minlength=size))
        return self

    def transform(self, keys):
        result = []
        for col in DIGIT_COLUMNS:
            posterior = np.full(len(keys), self.prior_, dtype="float64")
            for level, smooth in zip(self.levels, self.smooths):
                name = f"h_{col}_{level}"
                codes = keys[name].to_numpy(dtype="int64")
                count, sums = self.stats_[name]
                valid = (codes >= 0) & (codes < len(count))
                n = np.zeros(len(keys), dtype="float64")
                positive = np.zeros(len(keys), dtype="float64")
                n[valid], positive[valid] = count[codes[valid]], sums[codes[valid]]
                posterior = (positive + float(smooth) * posterior) / (n + float(smooth))
                result.append(posterior.astype("float32"))
        return np.column_stack(result)

    def fit_transform(self, keys, y):
        labels = np.asarray(y, dtype="int8")
        result = np.zeros((len(keys), 4 * len(DIGIT_COLUMNS)), dtype="float32")
        splitter = StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state)
        for train, valid in splitter.split(keys, labels):
            temporary = HierarchicalTargetEncoder(self.smooths, self.cv, self.random_state).fit(keys.iloc[train], labels[train])
            result[valid] = temporary.transform(keys.iloc[valid])
        self.fit(keys, labels)
        return result


class SharedDecimalEncoder:
    """Decimal label rates pooled across fields, then shrunk by field.

    Follows the MIT _SharedTokens method. The optional full_tokens switch adds
    last-whole GPT2 token and last-whole/decimal chain features. Vocabularies are
    fitted separately inside every cross-fit training fold. Only a tokenizer
    vocabulary is used; no pretrained model weights or outside predictions.
    """
    def __init__(self, cv=5, random_state=42, groups=None, pool_prior=50., field_prior=2000., full_tokens=False, chain_prior=200.):
        self.cv, self.random_state, self.groups = cv, random_state, groups
        self.pool_prior, self.field_prior = pool_prior, field_prior
        self.full_tokens, self.chain_prior = full_tokens, chain_prior

    @staticmethod
    def _decimals(data, column):
        values, inverse = np.unique(data[column].to_numpy(dtype="float64"), return_inverse=True)
        strings = [np.format_float_positional(value, unique=True, trim="0") for value in values]
        decimal = np.asarray([s.split(".", 1)[1] if "." in s else "" for s in strings], dtype=object)
        return decimal[inverse]

    def _select_groups(self, data):
        columns = [c for c in DIGIT_COLUMNS if data[c].nunique() >= 50 and np.any(data[c].to_numpy() != np.rint(data[c].to_numpy()))]
        many = [c for c in columns if data[c].nunique() > 1000]
        few = [c for c in columns if data[c].nunique() <= 1000]
        groups = []
        if many:
            groups += [("many_full", many, "decimal"), ("many_first", many, "first")]
        if few:
            groups += [("few_full", few, "decimal")]
            if self.full_tokens:
                groups += [("few_whole", few, "whole")]
        return groups

    def _last_whole(self, data, column):
        values, inverse = np.unique(data[column].to_numpy(dtype="float64"), return_inverse=True)
        texts = [" " + np.format_float_positional(value, unique=True, trim="0") for value in values]
        last_whole = []
        for encoding in self.tokenizer_.encode_batch(texts):
            tokens = encoding.tokens
            last_whole.append(tokens[tokens.index(".") - 1] if "." in tokens else tokens[-1])
        return np.asarray(last_whole, dtype=object)[inverse]

    def _parts(self, data, columns, kind):
        if kind == "whole":
            return [self._last_whole(data, col) for col in columns]
        parts = [self._decimals(data, col) for col in columns]
        if kind == "first":
            parts = [np.asarray([x[:1] for x in part], dtype=object) for part in parts]
        return parts

    def _chain(self, data, column):
        return np.asarray([str(a) + "|" + str(b) for a, b in zip(self._last_whole(data, column), self._decimals(data, column))], dtype=object)

    def fit(self, data, labels):
        y = np.asarray(labels, dtype="float64")
        self.prior_ = float(y.mean())
        if self.full_tokens:
            from tokenizers import Tokenizer
            self.tokenizer_ = Tokenizer.from_file(str(Path(__file__).resolve().parents[1] / "outputs/round4/references/gpt2_tokenizer/tokenizer.json"))
        self.groups_ = self.groups if self.groups is not None else self._select_groups(data)
        self.feature_names_ = [f"shared_{name}_{col}" for name, cols, _ in self.groups_ for col in cols]
        self.group_states_ = []
        for name, columns, kind in self.groups_:
            parts = self._parts(data, columns, kind)
            vocab = pd.Index(pd.unique(np.concatenate(parts)))
            codes = [vocab.get_indexer(p) for p in parts]
            sizes = [np.bincount(c, minlength=len(vocab)) for c in codes]
            hits = [np.bincount(c, weights=y, minlength=len(vocab)) for c in codes]
            pooled = (np.sum(hits, axis=0) + self.pool_prior * self.prior_) / (np.sum(sizes, axis=0) + self.pool_prior)
            self.group_states_.append((vocab, sizes, hits, pooled))
        self.chain_states_ = []
        if self.full_tokens:
            many = next((cols for name, cols, _ in self.groups_ if name == "many_full"), [])
            for col in many:
                chain = self._chain(data, col)
                vocab = pd.Index(pd.unique(chain))
                codes = vocab.get_indexer(chain)
                count, positive = np.bincount(codes, minlength=len(vocab)), np.bincount(codes, weights=y, minlength=len(vocab))
                self.chain_states_.append((col, vocab, count, positive))
                self.feature_names_.append(f"shared_chain_{col}")
        return self

    def transform(self, data):
        features = []
        leaned_on = {}
        for (name, columns, kind), (vocab, sizes, hits, pooled) in zip(self.groups_, self.group_states_):
            for col, values, count, positive in zip(columns, self._parts(data, columns, kind), sizes, hits):
                codes = vocab.get_indexer(values)
                valid = codes >= 0
                prediction = np.full(len(data), self.prior_, dtype="float32")
                code = codes[valid]
                prediction[valid] = (positive[code] + self.field_prior * pooled[code]) / (count[code] + self.field_prior)
                features.append(prediction)
                if name == "many_full":
                    leaned_on[col] = prediction
        for col, vocab, sizes, hits in self.chain_states_:
            codes = vocab.get_indexer(self._chain(data, col))
            valid = codes >= 0
            prediction = leaned_on[col].copy()
            code = codes[valid]
            prediction[valid] = (hits[code] + self.chain_prior * leaned_on[col][valid]) / (sizes[code] + self.chain_prior)
            features.append(prediction)
        return np.column_stack(features) if features else np.empty((len(data), 0), dtype="float32")

    def fit_transform(self, data, labels):
        y = np.asarray(labels, dtype="int8")
        groups = self.groups if self.groups is not None else self._select_groups(data)
        width = sum(len(cols) for _, cols, _ in groups)
        if self.full_tokens:
            width += sum(len(cols) for name, cols, _ in groups if name == "many_full")
        features = np.empty((len(data), width), dtype="float32")
        for fit, valid in StratifiedKFold(self.cv, shuffle=True, random_state=self.random_state).split(data, y):
            inner = SharedDecimalEncoder(self.cv, self.random_state, groups, self.pool_prior, self.field_prior, self.full_tokens, self.chain_prior)
            inner.fit(data.iloc[fit], y[fit])
            features[valid] = inner.transform(data.iloc[valid])
        self.fit(data, y)
        return features


class EncodingV4GLM(DigitGLM):
    def __init__(self, mode="hierarchy", smooths=(20.0,), hierarchy_smooths=(200.0, 100.0, 30.0, 10.0), splines=8, C=0.01, key_counts=True, te_cv=5, random_state=42, n_jobs=8, max_iter=1000):
        super().__init__(full_keys=True, smooths=smooths, splines=splines, C=C, joint=True, key_counts=key_counts, te_cv=te_cv, random_state=random_state, n_jobs=n_jobs, max_iter=max_iter)
        self.mode = mode
        self.hierarchy_smooths = hierarchy_smooths

    def _make_training_features(self, data, keys, labels):
        self.target_encoders_, self.te_columns_, self.encoder_columns_ = [], [], []
        blocks = [self._base_features(data, keys)]
        for smooth in self.smooths:
            encoder = TargetEncoder(target_type="binary", smooth=float(smooth), cv=self.te_cv, shuffle=True, random_state=self.random_state)
            names = [f"te_m{float(smooth):g}_{col}" for col in keys.columns]
            rates = encoder.fit_transform(keys, labels).astype("float32")
            self.target_encoders_.append(encoder)
            self.encoder_columns_.append(names)
            self.te_columns_.extend(names)
            blocks.append(pd.DataFrame(rates, columns=names))
        if self.mode == "hierarchy":
            self.hierarchy_encoder_ = HierarchicalTargetEncoder(self.hierarchy_smooths, self.te_cv, self.random_state)
            rates = self.hierarchy_encoder_.fit_transform(keys, labels)
            names = [f"hier_{col}_{level}" for col in DIGIT_COLUMNS for level in HierarchicalTargetEncoder.levels]
            self.hierarchy_columns_ = names
            self.te_columns_.extend(names)
            blocks.append(pd.DataFrame(rates, columns=names))
        if self.mode in ("shared", "shared_tokens"):
            self.shared_encoder_ = SharedDecimalEncoder(self.te_cv, self.random_state, full_tokens=self.mode == "shared_tokens")
            rates = self.shared_encoder_.fit_transform(data, labels)
            self.shared_columns_ = list(self.shared_encoder_.feature_names_)
            self.te_columns_.extend(self.shared_columns_)
            blocks.append(pd.DataFrame(rates, columns=self.shared_columns_))
        return pd.concat(blocks, axis=1)

    def fit(self, X, y):
        data = _frame(X)
        labels = np.asarray(y, dtype="int8")
        if len(data) != len(labels) or set(np.unique(labels)) != {0, 1}:
            raise ValueError("Matching binary labels required")
        self.classes_ = np.asarray([0, 1], dtype="int8")
        self.n_features_in_ = len(RAW)
        self.category_levels_ = {col: sorted(data[col].unique()) for col in CATEGORICAL}
        self.key_transformer_ = EncodingV4Keys(self.mode).fit(data)
        keys = self.key_transformer_.transform(data)
        features = self._make_training_features(data, keys, labels)
        self.tree_columns_ = list(features.columns)
        self.count_columns_ = [col for col in features if col.startswith("count_")]
        self.one_hot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="float64").fit(data[CATEGORICAL])
        if self.splines:
            self.quantile_ = QuantileTransformer(n_quantiles=min(1000, len(data)), subsample=min(200_000, len(data)), random_state=self.random_state)
            quantiles = self.quantile_.fit_transform(data[NUMERIC].to_numpy(dtype="float64"))
            self.spline_ = SplineTransformer(n_knots=self.splines, degree=3).fit(quantiles)
        design = self._design(features)
        self.scaler_ = StandardScaler().fit(design)
        self.logistic_ = LogisticRegression(C=self.C, solver="lbfgs", tol=1e-4, max_iter=self.max_iter)
        with threadpool_limits(limits=self.n_jobs):
            self.logistic_.fit(self.scaler_.transform(design), labels)
            self.training_logits_ = self.logistic_.decision_function(self.scaler_.transform(design))
        self.training_features_ = features
        self.fit_info_ = {"rows": len(data), "keys": len(keys.columns), "target_encoded_features": len(self.te_columns_), "design_features": design.shape[1], "solver_iterations": int(self.logistic_.n_iter_[0]), "inner_crossfit_folds": self.te_cv, "vocabulary_and_edges_fit_rows_only": True, "external_data_used": False, "interaction_rules_selected_using_labels": False, "mode": self.mode}
        if self.mode in ("shared", "shared_tokens"):
            self.fit_info_.update(shared_decimal_features=len(self.shared_columns_), shared_pool_prior=50., shared_field_prior=2000., shared_chain_prior=200., tokenizer_used=self.mode == "shared_tokens", shared_chain_used=self.mode == "shared_tokens")
        return self

    def transform_features(self, X):
        data = _frame(X)
        keys = self.key_transformer_.transform(data)
        blocks = [self._base_features(data, keys)]
        for encoder, names in zip(self.target_encoders_, self.encoder_columns_):
            blocks.append(pd.DataFrame(encoder.transform(keys).astype("float32"), columns=names))
        if self.mode == "hierarchy":
            blocks.append(pd.DataFrame(self.hierarchy_encoder_.transform(keys), columns=self.hierarchy_columns_))
        if self.mode in ("shared", "shared_tokens"):
            blocks.append(pd.DataFrame(self.shared_encoder_.transform(data), columns=self.shared_columns_))
        return pd.concat(blocks, axis=1)[self.tree_columns_]

    def restore_training_cache(self, X, y):
        data = _frame(X)
        if len(data) != self.fit_info_["rows"]:
            raise ValueError("Training cache requires original fit rows")
        keys = self.key_transformer_.transform(data)
        self.training_features_ = self._make_training_features(data, keys, np.asarray(y, dtype="int8"))[self.tree_columns_]
        with threadpool_limits(limits=self.n_jobs):
            self.training_logits_ = self.logistic_.decision_function(self.scaler_.transform(self._design(self.training_features_)))
        return self
