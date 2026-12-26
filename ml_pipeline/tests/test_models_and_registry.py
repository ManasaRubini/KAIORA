"""Unit tests for LSTM/GRU sequence classifiers and local model version registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.schema import FEATURE_DIM
from src.training.model_registry import (
    METADATA_FILENAME,
    list_model_versions,
    load_versioned_model,
    save_versioned_model,
)
from src.training.models import build_model


@pytest.mark.parametrize("arch", ["lstm", "gru"])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_model_forward_pass_with_mask(arch, bidirectional):
    model = build_model(
        architecture=arch,
        input_dim=FEATURE_DIM,
        num_classes=5,
        hidden_dim=32,
        num_layers=2,
        dropout=0.1,
        bidirectional=bidirectional,
    )
    x = torch.randn(4, 30, FEATURE_DIM)
    mask = torch.ones(4, 30, dtype=torch.bool)
    mask[0, 12:] = False  # Simulate short padded sequence

    logits = model(x, valid_mask=mask)
    assert logits.shape == (4, 5)
    assert torch.isfinite(logits).all()


def test_build_model_rejects_unknown_architecture():
    with pytest.raises(ValueError, match="Unsupported architecture"):
        build_model("cnn_only", FEATURE_DIM, 3)


def test_versioned_model_save_load_and_schema_guard(tmp_path):
    label_map = {"HELLO": 0, "HELP": 1, "THANK_YOU": 2}
    cfg = {
        "input_dim": FEATURE_DIM,
        "window_size": 30,
        "hidden_dim": 32,
        "num_layers": 1,
        "dropout": 0.1,
        "bidirectional": True,
    }
    model = build_model(
        "lstm",
        input_dim=FEATURE_DIM,
        num_classes=len(label_map),
        hidden_dim=32,
        num_layers=1,
        dropout=0.1,
        bidirectional=True,
    )
    out_dir = tmp_path / "lstm" / "v0.1.0"
    save_versioned_model(
        model=model,
        model_dir=out_dir,
        model_id="kaiora-isl-lstm",
        version="0.1.0",
        architecture="lstm",
        training_config=cfg,
        label_map=label_map,
        dataset_ref="synthetic_test_only",
        metrics=None,
        validated=False,
    )

    loaded, meta = load_versioned_model(out_dir)
    assert meta["model_version"] == "0.1.0"
    assert meta["validated"] is False
    assert meta["metrics"] is None
    assert loaded(torch.randn(2, 30, FEATURE_DIM)).shape == (2, 3)

    listed = list_model_versions(tmp_path)
    assert len(listed) == 1

    # Tamper schema version -> loader must refuse incompatible checkpoint
    meta_file = out_dir / METADATA_FILENAME
    bad_meta = json.loads(meta_file.read_text(encoding="utf-8"))
    bad_meta["input_spec"]["schema_version"] = "legacy-v0"
    meta_file.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible model schema_version"):
        load_versioned_model(out_dir)
