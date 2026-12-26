"""Tests for Phase 6 Task 6.1: offline model evaluation dashboard API."""

from __future__ import annotations

import json

from app import create_app


def test_evaluation_api_reads_real_metadata_and_renders_dashboard(tmp_path):
    model_dir = tmp_path / "lstm" / "v0.5.0"
    model_dir.mkdir(parents=True)
    metadata = {
        "model_id": "kaiora-isl-lstm",
        "model_version": "0.5.0",
        "architecture": "lstm",
        "created_at_utc": "2026-12-26T13:18:07+00:00",
        "input_spec": {"schema_version": "kaiora-lm-v1", "input_dim": 217, "window_size": 30},
        "vocabulary": {"num_classes": 9},
        "training_config": {"hidden_dim": 96, "mask_face": True, "augment": True},
        "validated": False,
        "metrics": {
            "evaluation_mode": "clip_level_unverified_signers",
            "train": {"num_windows": 312, "accuracy": 0.9936},
            "val": {"num_windows": 70, "accuracy": 0.9714},
            "test_clip_level": {
                "num_windows": 53,
                "accuracy": 0.9434,
                "f1_macro": 0.9251,
                "mean_conf_correct": 0.9296,
                "mean_conf_incorrect": 0.6038,
                "inference_latency": {"mean_ms": 1.32, "p95_ms": 1.528},
                "labels": ["A", "B"],
                "confusion_matrix": [[2, 0], [0, 1]],
            },
        },
    }
    (model_dir / "model_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    app = create_app(
        config_override={
            "FLASK_ENV": "testing",
            "TESTING": True,
            "DEBUG": False,
            "ALLOWED_ORIGINS": ["http://localhost:5173"],
            "MODELS_ROOT": str(tmp_path),
        }
    )
    client = app.test_client()

    res = client.get("/api/evaluation/models")
    assert res.status_code == 200
    body = res.get_json()
    assert body["models_count"] == 1
    m = body["models"][0]
    assert m["model_version"] == "0.5.0"
    assert m["validated"] is False
    assert m["test"]["calibration_gap"] == 0.3258
    assert m["train_test_gap"] == 0.0502

    dash = client.get("/api/evaluation/dashboard")
    assert dash.status_code == 200
    assert b"Kaiora" in dash.data
    assert b"Honest Research Notice" in dash.data
