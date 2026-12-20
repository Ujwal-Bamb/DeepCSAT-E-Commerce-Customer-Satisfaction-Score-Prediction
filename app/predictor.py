"""Standalone CPU inference module for the trained DeepCSAT PyTorch ANN.

Loads the six artifacts under artifacts/deepcsat_ann/ using paths relative to
this file so inference works regardless of the current working directory.
Reuses build_features() directly from artifacts/deepcsat_ann/features.py with
zero duplicated feature-engineering logic.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts" / "deepcsat_ann"

REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "model.pt",
    "config.json",
    "preprocessor.joblib",
    "feature_schema.json",
    "features.py",
    "README.md",
)

# Raw ticket columns required for meaningful single or batch inference
REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "Issue_reported at",
    "issue_responded",
    "channel_name",
    "category",
    "Sub-category",
    "Tenure Bucket",
    "Agent Shift",
    "Manager",
)

# Optional raw columns (missing values handled safely by build_features + preprocessor)
OPTIONAL_RAW_COLUMNS: tuple[str, ...] = (
    "order_date_time",
    "Item_price",
    "Product_category",
)

RATING_SCALE = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)


class DeepCSATNet(nn.Module):
    """Two-hidden-layer MLP matching the trained model.pt state dict."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int = 5,
        hidden_dims: tuple[int, int] = (256, 128),
        dropout: tuple[float, float] = (0.35, 0.25),
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.SiLU(),
            nn.Dropout(dropout[0]),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.SiLU(),
            nn.Dropout(dropout[1]),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _load_features_module(features_path: Path) -> Any:
    """Dynamically load artifacts/deepcsat_ann/features.py without global sys.path side effects."""
    spec = importlib.util.spec_from_file_location("deepcsat_artifact_features", features_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load features module from {features_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DeepCSATPredictor:
    """Loads saved DeepCSAT ANN artifacts and serves single and batch predictions."""

    def __init__(self, artifact_dir: str | Path | None = None, device: str = "cpu") -> None:
        self.artifact_dir = Path(artifact_dir).resolve() if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
        self.device = torch.device(device)

        if not self.artifact_dir.exists():
            raise FileNotFoundError(f"Artifact directory not found: {self.artifact_dir}")

        missing_files = [name for name in REQUIRED_ARTIFACT_FILES if not (self.artifact_dir / name).is_file()]
        if missing_files:
            raise FileNotFoundError(
                f"Missing required artifact file(s) in {self.artifact_dir}: {missing_files}"
            )

        with open(self.artifact_dir / "config.json", "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        with open(self.artifact_dir / "feature_schema.json", "r", encoding="utf-8") as f:
            self.schema: dict[str, Any] = json.load(f)

        self.features_module = _load_features_module(self.artifact_dir / "features.py")
        self.build_features = self.features_module.build_features
        self.prohibited_columns: tuple[str, ...] = tuple(self.features_module.PROHIBITED_COLUMNS)
        self.all_primary_features: list[str] = list(self.schema["all_primary_features"])
        self.categorical_features: list[str] = list(self.schema["categorical_features"])

        self.preprocessor = joblib.load(self.artifact_dir / "preprocessor.joblib")
        expected_pre_cols = list(getattr(self.preprocessor, "feature_names_in_", []))
        if expected_pre_cols != self.all_primary_features:
            raise ValueError(
                "Schema mismatch between preprocessor.joblib and feature_schema.json: "
                f"{expected_pre_cols} != {self.all_primary_features}"
            )

        self.in_dim = int(self.config["in_dim"])
        self.num_classes = int(self.config["num_classes"])
        if self.num_classes != 5:
            raise ValueError(f"Expected 5 CSAT classes, got {self.num_classes}")

        hidden_dims = tuple(int(v) for v in self.config["hidden_dims"])
        dropout = tuple(float(v) for v in self.config["dropout"])
        self.model = DeepCSATNet(
            in_dim=self.in_dim,
            num_classes=self.num_classes,
            hidden_dims=hidden_dims,  # type: ignore[arg-type]
            dropout=dropout,  # type: ignore[arg-type]
        ).to(self.device)

        try:
            state_dict = torch.load(
                self.artifact_dir / "model.pt",
                map_location=self.device,
                weights_only=True,
            )
        except TypeError:
            print("Note: installed PyTorch version does not support weights_only=True; falling back to default torch.load().")
            state_dict = torch.load(self.artifact_dir / "model.pt", map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def get_categorical_options(self) -> dict[str, list[str]]:
        """Return sorted known category labels extracted from the fitted OneHotEncoder."""
        ohe = self.preprocessor.named_transformers_["cat"].named_steps["ohe"]
        options: dict[str, list[str]] = {}
        for col, cats in zip(self.categorical_features, ohe.categories_):
            options[col] = [str(c) for c in cats]
        return options

    def _transform(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Build leak-free features and run the fitted preprocessor with dimension checks."""
        feat_df = self.build_features(raw_df)
        if list(feat_df.columns) != self.all_primary_features:
            raise ValueError(
                "build_features() returned unexpected columns: "
                f"{list(feat_df.columns)} != {self.all_primary_features}"
            )
        X = self.preprocessor.transform(feat_df).astype(np.float32)
        if X.ndim != 2 or X.shape[1] != self.in_dim:
            raise ValueError(
                f"Transformed feature dimension mismatch: expected ({len(raw_df)}, {self.in_dim}), got {X.shape}"
            )
        return X

    def _predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Run forward pass on CPU (or configured device) and return (N, 5) softmax probabilities."""
        tensor_x = torch.tensor(X, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits = self.model(tensor_x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        if probs.shape != (len(X), self.num_classes):
            raise ValueError(f"Unexpected probability output shape: {probs.shape}")
        return probs

    def validate_raw_dataframe(self, raw_df: pd.DataFrame) -> list[str]:
        """Validate batch DataFrame and return non-fatal warnings (e.g., ignored leakage columns)."""
        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")
        if raw_df.empty:
            raise ValueError("Input DataFrame is empty. Provide at least one support ticket row.")

        missing_req = [col for col in REQUIRED_RAW_COLUMNS if col not in raw_df.columns]
        if missing_req:
            raise ValueError(f"Missing required input column(s): {missing_req}")

        ignored = [col for col in self.prohibited_columns if col in raw_df.columns]
        warnings: list[str] = []
        if ignored:
            warnings.append(
                "Ignored prohibited/post-survey column(s) to prevent leakage: " + ", ".join(ignored)
            )
        return warnings

    def predict_batch(self, raw_df: pd.DataFrame, strict_columns: bool = True) -> pd.DataFrame:
        """Predict CSAT ratings (1-5) and class probabilities for a DataFrame of tickets."""
        if not isinstance(raw_df, pd.DataFrame):
            raise TypeError("raw_df must be a pandas DataFrame.")
        if raw_df.empty:
            raise ValueError("raw_df is empty. Provide at least one row for prediction.")

        if strict_columns:
            self.validate_raw_dataframe(raw_df)

        # Strip prohibited columns explicitly before feature construction
        safe_df = raw_df.drop(columns=[c for c in self.prohibited_columns if c in raw_df.columns], errors="ignore")
        X = self._transform(safe_df)
        probs = self._predict_proba_matrix(X)
        pred_csat = probs.argmax(axis=1) + 1
        expected_rating = probs @ RATING_SCALE
        max_conf = probs.max(axis=1)

        result = pd.DataFrame(
            {
                "predicted_csat": pred_csat.astype(int),
                "prob_csat_1": np.round(probs[:, 0], 6),
                "prob_csat_2": np.round(probs[:, 1], 6),
                "prob_csat_3": np.round(probs[:, 2], 6),
                "prob_csat_4": np.round(probs[:, 3], 6),
                "prob_csat_5": np.round(probs[:, 4], 6),
                "expected_rating": np.round(expected_rating, 4),
                "max_confidence": np.round(max_conf, 4),
            },
            index=raw_df.index,
        )
        return result

    def predict_single(self, record: dict[str, Any]) -> dict[str, Any]:
        """Predict CSAT rating (1-5) and five class probabilities for a single ticket dict."""
        if not isinstance(record, dict):
            raise TypeError("record must be a dictionary.")
        if not record:
            raise ValueError("record is empty. Provide ticket interaction fields.")

        raw_df = pd.DataFrame([record])
        preds = self.predict_batch(raw_df, strict_columns=False)
        row = preds.iloc[0]

        probs_dict = {
            rating: float(row[f"prob_csat_{rating}"])
            for rating in range(1, 6)
        }
        return {
            "predicted_csat": int(row["predicted_csat"]),
            "probabilities": probs_dict,
            "expected_rating": float(row["expected_rating"]),
            "max_confidence": float(row["max_confidence"]),
            "ignored_prohibited_fields": [c for c in self.prohibited_columns if c in record],
        }
