"""Portable, numeric-only additive trees. sklearn is used for fitting only."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from ..c0_dynamics.control import pack

KEYS = ("feature", "left", "right", "threshold", "value", "bias", "columns")


@dataclass(frozen=True)
class Trees:
    feature: np.ndarray
    left: np.ndarray
    right: np.ndarray
    threshold: np.ndarray
    value: np.ndarray
    bias: float
    columns: int

    def __post_init__(self):
        shape = self.feature.shape
        if len(shape) != 2 or min(shape) < 1 or self.columns < 1 or not np.isfinite(self.bias):
            raise ValueError("Bad forest")
        for key in KEYS[:5]:
            a = getattr(self, key)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid tree nodes")
        id_ = np.arange(shape[1])
        if np.any((self.feature < 0) | (self.feature >= self.columns)):
            raise ValueError("Invalid tree feature")
        for a in (self.left, self.right):
            if np.any((a < id_) | (a >= shape[1])):
                raise ValueError("Invalid tree structure")

    def __call__(self, x):
        if x.ndim != 2 or x.shape[1] != self.columns or not np.isfinite(x).all():
            raise ValueError("Expected finite frame descriptors")
        chunks = []
        for start in range(0, len(x), 2048):
            block = x[start : start + 2048]
            tree = np.arange(len(self.value))[:, None]
            row = np.arange(len(block))
            index = np.zeros((len(self.value), len(block)), dtype=np.int32)
            for _ in range(self.feature.shape[1]):
                column = self.feature[tree, index]
                flag = block[row, column] <= self.threshold[tree, index]
                new = np.where(flag, self.left[tree, index], self.right[tree, index])
                if np.array_equal(index, new):
                    break
                index = new
            chunks.append(self.bias + self.value[tree, index].sum(axis=0))
        return np.concatenate(chunks) if chunks else np.empty(0)

    def write(self, path, version):
        pack(path, version=version, **{k: getattr(self, k) for k in KEYS})


def read(path, version):
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(KEYS) | {"version"} or str(z["version"]) != version:
            raise ValueError("Unrecognized tree calibration")
        return Trees(*(z[k] for k in KEYS[:5]), float(z["bias"]), int(z["columns"]))


def fit(x, y, w, *, steps=90, leaves=15):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_limits

    if x.ndim != 2 or y.shape != w.shape or y.shape != (len(x),) or not np.all(w > 0):
        raise ValueError("Unaligned regression training set")
    with threadpool_limits(limits=1):
        reg = HistGradientBoostingRegressor(
            learning_rate=0.075,
            max_iter=steps,
            max_leaf_nodes=leaves,
            max_depth=6,
            min_samples_leaf=80,
            l2_regularization=2.0,
            early_stopping=False,
            random_state=2312,
        )
        reg.fit(x, y, sample_weight=w / np.mean(w))
        truth = reg.predict(x)
    shape = (steps, 2 * leaves - 1)
    feature = np.zeros(shape, np.int32)
    threshold = np.zeros(shape)
    value = np.zeros(shape)
    left = np.broadcast_to(np.arange(shape[1], dtype=np.int32), shape).copy()
    right = left.copy()
    for j, (predictor,) in enumerate(reg._predictors):
        nodes = predictor.nodes
        inner = np.flatnonzero(nodes["is_leaf"] == 0)
        if nodes["is_categorical"].any():
            raise ValueError("Only real-valued splits are allowed")
        for field, key in (
            (feature, "feature_idx"),
            (threshold, "num_threshold"),
            (left, "left"),
            (right, "right"),
        ):
            field[j, inner] = nodes[key][inner]
        value[j, : len(nodes)] = nodes["value"]
    model = Trees(
        feature, left, right, threshold, value, float(reg._baseline_prediction.item()), x.shape[1]
    )
    np.testing.assert_allclose(model(x), truth, rtol=1e-11, atol=1e-12)
    return model


def checksum(path):
    """Hash the actual arrays independently of ZIP file metadata."""
    h = sha256()
    with np.load(path, allow_pickle=False) as z:
        for key in sorted(z.files):
            a = z[key]
            if a.dtype.kind not in "fiub" and not (a.dtype.kind == "U" and a.ndim == 0):
                raise ValueError("Only numeric arrays and scalar identifiers")
            if a.dtype.kind != "U" and not np.isfinite(a).all():
                raise ValueError("Non-finite model")
            h.update(f"{key}:{a.dtype.str}:{a.shape}:".encode())
            h.update(a.tobytes())
    return h.hexdigest()
