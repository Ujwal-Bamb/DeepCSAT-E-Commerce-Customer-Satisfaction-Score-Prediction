"""Automated pytest suite for DeepCSATPredictor and saved ANN artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.predictor import (
    DEFAULT_ARTIFACT_DIR,
    DeepCSATNet,
    DeepCSATPredictor,
)


@pytest.fixture(scope="module")
def predictor() -> DeepCSATPredictor:
    return DeepCSATPredictor(artifact_dir=DEFAULT_ARTIFACT_DIR, device="cpu")


@pytest.fixture()
def valid_record() -> dict:
    return {
        "Issue_reported at": "15/08/2023 14:30",
        "issue_responded": "15/08/2023 14:42",
        "order_date_time": "10/08/2023 09:00",
        "Item_price": 1299.0,
        "channel_name": "Inbound",
        "category": "Returns",
        "Sub-category": "Reverse Pickup Enquiry",
        "Product_category": "Electronics",
        "Tenure Bucket": "0-30",
        "Agent Shift": "Morning",
        "Manager": "Emily Chen",
    }


def test_artifact_loading(predictor: DeepCSATPredictor) -> None:
    """1. Verify all artifacts load with expected dimensions and config."""
    assert predictor.in_dim == 110
    assert predictor.num_classes == 5
    assert predictor.config["hidden_dims"] == [256, 128]
    assert predictor.config["activation"] == "SiLU"
    assert predictor.config["batch_norm"] is True
    assert list(predictor.preprocessor.feature_names_in_) == predictor.all_primary_features

    with pytest.raises(FileNotFoundError):
        DeepCSATPredictor(artifact_dir=REPO_ROOT / "nonexistent_artifacts_dir")


def test_single_record_prediction(predictor: DeepCSATPredictor, valid_record: dict) -> None:
    """2. Verify single-record prediction returns valid schema, rating, and probs."""
    res = predictor.predict_single(valid_record)
    assert isinstance(res["predicted_csat"], int)
    assert 1 <= res["predicted_csat"] <= 5
    assert set(res["probabilities"].keys()) == {1, 2, 3, 4, 5}
    prob_sum = sum(res["probabilities"].values())
    assert np.isclose(prob_sum, 1.0, atol=1e-4)
    assert 1.0 <= res["expected_rating"] <= 5.0
    assert 0.0 <= res["max_confidence"] <= 1.0


def test_batch_prediction_and_dimensions(predictor: DeepCSATPredictor, valid_record: dict) -> None:
    """3 & 7. Verify batch prediction output shape, columns, and probability sums."""
    rows = [valid_record.copy() for _ in range(4)]
    rows[1]["channel_name"] = "Email"
    rows[2]["Agent Shift"] = "Split"
    rows[3]["Item_price"] = 9500.0
    df = pd.DataFrame(rows)

    out = predictor.predict_batch(df, strict_columns=True)
    expected_cols = [
        "predicted_csat",
        "prob_csat_1",
        "prob_csat_2",
        "prob_csat_3",
        "prob_csat_4",
        "prob_csat_5",
        "expected_rating",
        "max_confidence",
    ]
    assert list(out.columns) == expected_cols
    assert len(out) == 4
    assert out["predicted_csat"].between(1, 5).all()

    prob_cols = [f"prob_csat_{k}" for k in range(1, 6)]
    row_sums = out[prob_cols].sum(axis=1).values
    assert np.allclose(row_sums, 1.0, atol=1e-4)


def test_missing_value_and_negative_timestamp_handling(predictor: DeepCSATPredictor) -> None:
    """4. Verify missing optional fields and negative timestamp deltas do not crash."""
    record = {
        "Issue_reported at": "15/08/2023 14:30",
        "issue_responded": "15/08/2023 14:00",  # negative delta
        "order_date_time": None,
        "Item_price": None,
        "channel_name": "Inbound",
        "category": None,
        "Sub-category": None,
        "Product_category": None,
        "Tenure Bucket": "0-30",
        "Agent Shift": "Morning",
        "Manager": "John Smith",
    }
    res = predictor.predict_single(record)
    assert 1 <= res["predicted_csat"] <= 5
    assert np.isclose(sum(res["probabilities"].values()), 1.0, atol=1e-4)


def test_unseen_categorical_values(predictor: DeepCSATPredictor, valid_record: dict) -> None:
    """5. Verify unseen categorical values are handled gracefully by OneHotEncoder."""
    rec = valid_record.copy()
    rec["channel_name"] = "NewSocialChannel"
    rec["category"] = "UnknownFutureCategory"
    rec["Sub-category"] = "NewSubcategory"
    rec["Manager"] = "New Manager"
    res = predictor.predict_single(rec)
    assert 1 <= res["predicted_csat"] <= 5
    assert np.isclose(sum(res["probabilities"].values()), 1.0, atol=1e-4)


def test_invalid_input_handling(predictor: DeepCSATPredictor) -> None:
    """6. Verify invalid/empty inputs raise explicit errors."""
    with pytest.raises(ValueError):
        predictor.predict_single({})
    with pytest.raises(TypeError):
        predictor.predict_single(["not", "a", "dict"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        predictor.predict_batch(pd.DataFrame())
    with pytest.raises(ValueError):
        predictor.predict_batch(pd.DataFrame([{"channel_name": "Inbound"}]), strict_columns=True)
    with pytest.raises(TypeError):
        predictor.predict_batch({"channel_name": "Inbound"})  # type: ignore[arg-type]


def test_prohibited_columns_ignored(predictor: DeepCSATPredictor, valid_record: dict) -> None:
    """Ensure prohibited post-survey columns never influence predictions."""
    clean_res = predictor.predict_single(valid_record)
    dirty_rec = valid_record.copy()
    dirty_rec["Customer Remarks"] = "Terrible service, worst experience ever!"
    dirty_rec["Survey_response_Date"] = "20-Aug-23"
    dirty_rec["Unique id"] = "abc-123"
    dirty_rec["Order_id"] = "ord-999"
    dirty_res = predictor.predict_single(dirty_rec)

    assert clean_res["predicted_csat"] == dirty_res["predicted_csat"]
    for k in range(1, 6):
        assert np.isclose(clean_res["probabilities"][k], dirty_res["probabilities"][k], atol=1e-6)
    assert "Customer Remarks" in dirty_res["ignored_prohibited_fields"]


def test_standalone_parity_with_raw_saved_model(predictor: DeepCSATPredictor, valid_record: dict) -> None:
    """10. Verify exact parity between DeepCSATPredictor and directly reloaded artifacts."""
    with open(DEFAULT_ARTIFACT_DIR / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    pre = joblib.load(DEFAULT_ARTIFACT_DIR / "preprocessor.joblib")
    model = DeepCSATNet(
        in_dim=cfg["in_dim"],
        num_classes=cfg["num_classes"],
        hidden_dims=tuple(cfg["hidden_dims"]),
        dropout=tuple(cfg["dropout"]),
    )
    model.load_state_dict(torch.load(DEFAULT_ARTIFACT_DIR / "model.pt", map_location="cpu"))
    model.eval()

    raw_df = pd.DataFrame([valid_record])
    feat_df = predictor.build_features(raw_df)
    X = pre.transform(feat_df).astype(np.float32)
    with torch.no_grad():
        raw_probs = torch.softmax(model(torch.tensor(X)), dim=1).numpy()[0]

    pred_out = predictor.predict_single(valid_record)
    pred_probs = np.array([pred_out["probabilities"][k] for k in range(1, 6)], dtype=np.float32)

    assert pred_out["predicted_csat"] == int(raw_probs.argmax() + 1)
    assert np.max(np.abs(raw_probs - pred_probs)) < 1e-5


def test_categorical_options_populated(predictor: DeepCSATPredictor) -> None:
    """Verify UI dropdown helper returns fitted categories for all categorical features."""
    opts = predictor.get_categorical_options()
    assert set(opts.keys()) == set(predictor.categorical_features)
    assert "Inbound" in opts["channel_name"]
    assert "Morning" in opts["Agent Shift"]
