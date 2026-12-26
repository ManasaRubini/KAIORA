"""Pipeline smoke tests for training and honest metric reporting.

NOTE: Uses tiny synthetic arrays solely to verify code execution and leakage guards.
These numbers are NOT real ISL recognition results.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.schema import FEATURE_DIM, SCHEMA_VERSION
from src.training.train import train_and_evaluate


def _make_synthetic_manifest(tmp_path: Path) -> Path:
    lm_dir = tmp_path / "data" / "landmarks"
    lm_dir.mkdir(parents=True)
    rng = np.random.default_rng(123)

    samples = []
    specs = [
        ("signer_01", "train"),
        ("signer_02", "val"),
        ("signer_03", "test"),
    ]
    for signer_id, split in specs:
        for label, offset in (("SYNTH_A", -1.5), ("SYNTH_B", 1.5)):
            arr = rng.normal(loc=offset, scale=0.1, size=(24, FEATURE_DIM)).astype(np.float32)
            fname = f"{label}_{signer_id}.npy"
            np.save(lm_dir / fname, arr)
            samples.append(
                {
                    "sample_id": f"{label}_{signer_id}",
                    "signer_id": signer_id,
                    "gloss_label": label,
                    "split": split,
                    "schema_version": SCHEMA_VERSION,
                    "landmark_file": f"data/landmarks/{fname}",
                }
            )

    manifest_path = tmp_path / "data" / "dataset_manifest.json"
    manifest_path.write_text(json.dumps({"samples": samples}), encoding="utf-8")
    return manifest_path


@pytest.mark.parametrize("arch", ["lstm", "gru"])
def test_train_and_evaluate_pipeline_saves_versioned_metrics(tmp_path, arch):
    manifest_path = _make_synthetic_manifest(tmp_path)
    out_dir, metrics = train_and_evaluate(
        manifest_path=manifest_path,
        architecture=arch,
        version="0.0.1-smoke",
        output_root=tmp_path / "models",
        window_size=12,
        stride=6,
        hidden_dim=16,
        num_layers=1,
        dropout=0.0,
        epochs=2,
        batch_size=4,
        ml_root=tmp_path,
    )

    assert (out_dir / "weights.pt").exists()
    meta = json.loads((out_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert meta["validated"] is False
    assert meta["architecture"] == arch

    for split_key in ("train", "val", "test_signer_independent"):
        split_m = metrics[split_key]
        assert split_m["num_windows"] > 0
        assert "precision_macro" in split_m
        assert "recall_macro" in split_m
        assert "f1_macro" in split_m
        assert "confusion_matrix" in split_m
        assert split_m["inference_latency"]["mean_ms"] > 0.0
