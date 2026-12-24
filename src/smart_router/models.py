"""Models, probability calibration, JSON feature encoding (no pickle), and ONNX export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import pandas as pd
import xgboost as xgb
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from smart_router.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p_clip / (1.0 - p_clip))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


@dataclass
class FeatureEncoder:
    """Deterministic, JSON-serializable encoder shared by training, ONNX export, and serving."""

    numeric_cols: list[str]
    categorical_cols: list[str]
    categories: dict[str, list[str]]

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        numeric_cols: list[str] | tuple[str, ...] = NUMERIC_FEATURES,
        categorical_cols: list[str] | tuple[str, ...] = CATEGORICAL_FEATURES,
    ) -> "FeatureEncoder":
        cats = {col: sorted(str(v) for v in df[col].dropna().unique()) for col in categorical_cols}
        return cls(list(numeric_cols), list(categorical_cols), cats)

    @property
    def output_dim(self) -> int:
        return len(self.numeric_cols) + sum(len(self.categories[c]) for c in self.categorical_cols)

    @property
    def feature_names(self) -> list[str]:
        names = list(self.numeric_cols)
        for col in self.categorical_cols:
            names.extend(f"{col}={val}" for val in self.categories[col])
        return names

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        mat = np.zeros((n, self.output_dim), dtype=np.float32)
        offset = 0
        for col in self.numeric_cols:
            mat[:, offset] = df[col].to_numpy(dtype=np.float32)
            offset += 1
        for col in self.categorical_cols:
            cat_index = {v: i for i, v in enumerate(self.categories[col])}
            vals = df[col].to_numpy()
            for r in range(n):
                idx = cat_index.get(str(vals[r]))
                if idx is not None:
                    mat[r, offset + idx] = 1.0
            offset += len(self.categories[col])
        return mat

    def transform_one(self, row: dict[str, Any]) -> np.ndarray:
        vec = np.zeros((1, self.output_dim), dtype=np.float32)
        offset = 0
        for col in self.numeric_cols:
            vec[0, offset] = float(row[col])
            offset += 1
        for col in self.categorical_cols:
            cat_list = self.categories[col]
            val = str(row[col])
            if val in cat_list:
                vec[0, offset + cat_list.index(val)] = 1.0
            offset += len(cat_list)
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "categories": self.categories,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureEncoder":
        return cls(
            numeric_cols=list(data["numeric_cols"]),
            categorical_cols=list(data["categorical_cols"]),
            categories={k: list(v) for k, v in data["categories"].items()},
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: Path) -> "FeatureEncoder":
        return cls.from_dict(json.loads(path.read_text()))


@dataclass
class PlattCalibrator:
    """Two-parameter Platt scaling on log-odds, stored purely in JSON."""

    scale: float = 1.0
    bias: float = 0.0

    @classmethod
    def fit(cls, raw_probs: np.ndarray, y_true: np.ndarray) -> "PlattCalibrator":
        z = _logit(raw_probs).astype(np.float64)
        y = y_true.astype(np.float64)

        def nll(params: np.ndarray) -> float:
            a, b = params
            pred = np.clip(_sigmoid(a * z + b), 1e-7, 1.0 - 1e-7)
            return float(-np.mean(y * np.log(pred) + (1.0 - y) * np.log(1.0 - pred)) + 1e-4 * (a - 1.0) ** 2)

        res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
        return cls(scale=float(res.x[0]), bias=float(res.x[1]))

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        return _sigmoid(self.scale * _logit(raw_probs) + self.bias).astype(np.float32)

    def to_dict(self) -> dict[str, float]:
        return {"scale": self.scale, "bias": self.bias}

    @classmethod
    def from_dict(cls, data: dict[str, float]) -> "PlattCalibrator":
        return cls(scale=float(data["scale"]), bias=float(data["bias"]))


@dataclass
class TrainedAuthModels:
    encoder: FeatureEncoder
    logreg_scaler: StandardScaler
    logreg: LogisticRegression
    lgb_model: lgb.LGBMClassifier
    xgb_model: xgb.XGBClassifier
    lgb_calibrator: PlattCalibrator
    xgb_calibrator: PlattCalibrator


def train_auth_models(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    seed: int = 42,
) -> TrainedAuthModels:
    """Train Logistic Regression baseline, LightGBM, and XGBoost on time-split data."""
    encoder = FeatureEncoder.fit(train_df)
    x_tr = encoder.transform(train_df)
    y_tr = train_df["authorized"].to_numpy(dtype=np.int32)
    x_va = encoder.transform(val_df)
    y_va = val_df["authorized"].to_numpy(dtype=np.int32)

    scaler = StandardScaler()
    x_tr_scaled = scaler.fit_transform(x_tr)
    logreg = LogisticRegression(max_iter=500, C=0.5, random_state=seed)
    logreg.fit(x_tr_scaled, y_tr)

    lgb_model = lgb.LGBMClassifier(
        n_estimators=320,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        min_child_samples=120,
        subsample=0.80,
        colsample_bytree=0.80,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    lgb_model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    xgb_model = xgb.XGBClassifier(
        n_estimators=260,
        learning_rate=0.05,
        max_depth=5,
        min_child_weight=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=1.5,
        eval_metric="logloss",
        early_stopping_rounds=30,
        random_state=seed,
        n_jobs=4,
    )
    xgb_model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)

    # Fit Platt calibrators strictly on validation split (never train split!).
    lgb_raw_va = lgb_model.predict_proba(x_va)[:, 1]
    xgb_raw_va = xgb_model.predict_proba(x_va)[:, 1]
    lgb_cal = PlattCalibrator.fit(lgb_raw_va, y_va)
    xgb_cal = PlattCalibrator.fit(xgb_raw_va, y_va)

    return TrainedAuthModels(
        encoder=encoder,
        logreg_scaler=scaler,
        logreg=logreg,
        lgb_model=lgb_model,
        xgb_model=xgb_model,
        lgb_calibrator=lgb_cal,
        xgb_calibrator=xgb_cal,
    )


def train_chargeback_model(
    df: pd.DataFrame,
    cb_numeric: list[str],
    cb_cat: list[str],
    seed: int = 42,
) -> tuple[FeatureEncoder, lgb.LGBMClassifier]:
    """Train conditional P(chargeback | authorized) strictly on MATURED authorized transactions."""
    matured = df[(df["authorized"] == 1) & (df["chargeback_matured"] == 1)].copy()
    encoder = FeatureEncoder.fit(matured, numeric_cols=cb_numeric, categorical_cols=cb_cat)
    x = encoder.transform(matured)
    y = matured["chargeback"].to_numpy(dtype=np.int32)
    model = lgb.LGBMClassifier(
        n_estimators=140,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=30,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )
    model.fit(x, y)
    return encoder, model


def export_lgbm_to_onnx(
    model: lgb.LGBMClassifier,
    n_features: int,
    out_path: Path,
    sample_x: np.ndarray,
) -> float:
    """Export LightGBM classifier to ONNX (zipmap=False for fast float32 tensor output) and verify parity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_lightgbm(
        model.booster_,
        initial_types=initial_type,
        target_opset=15,
        zipmap=False,
    )
    out_path.write_bytes(onnx_model.SerializeToString())

    # Verify numerical parity between LightGBM and ONNX Runtime.
    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: sample_x.astype(np.float32)})
    ort_probs = np.asarray(ort_out[1])[:, 1]
    lgb_probs = model.predict_proba(sample_x.astype(np.float32))[:, 1]
    return float(np.max(np.abs(ort_probs - lgb_probs)))


class OnnxCalibratedPredictor:
    """Thread-safe CPU ONNX Runtime predictor with JSON Platt calibration."""

    def __init__(self, onnx_path: Path, encoder: FeatureEncoder, calibrator: PlattCalibrator) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.encoder = encoder
        self.calibrator = calibrator

    def predict_batch(self, x_float32: np.ndarray) -> np.ndarray:
        raw_out = self.session.run(None, {self.input_name: x_float32})
        raw_probs = np.asarray(raw_out[1], dtype=np.float32)[:, 1]
        return self.calibrator.transform(raw_probs)

    def predict_one(self, row: dict[str, Any]) -> float:
        x = self.encoder.transform_one(row)
        return float(self.predict_batch(x)[0])
