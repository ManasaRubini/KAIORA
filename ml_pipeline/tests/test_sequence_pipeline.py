"""Unit tests for rolling sequence buffer, sliding windows, and manifest dataset loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.inference.sequence_buffer import RollingSequenceBuffer, extract_sliding_windows
from src.landmarks.schema import FEATURE_DIM, SCHEMA_VERSION
from src.training.dataset import build_label_map, load_split_windows


def test_rolling_buffer_waits_for_full_and_respects_stride():
    buf = RollingSequenceBuffer(window_size=4, stride=2, feature_dim=FEATURE_DIM)
    for i in range(3):
        buf.push(np.full((FEATURE_DIM,), float(i), dtype=np.float32))
        assert buf.is_ready_to_predict() is False

    # Frame 4 fills the buffer -> ready immediately
    buf.push(np.full((FEATURE_DIM,), 3.0, dtype=np.float32))
    assert buf.is_ready_to_predict() is True
    win = buf.pop_window()
    assert win.shape == (4, FEATURE_DIM)
    assert win[0, 0] == 0.0 and win[-1, 0] == 3.0

    # Stride = 2: frame 5 not ready, frame 6 ready
    buf.push(np.full((FEATURE_DIM,), 4.0, dtype=np.float32))
    assert buf.is_ready_to_predict() is False
    buf.push(np.full((FEATURE_DIM,), 5.0, dtype=np.float32))
    assert buf.is_ready_to_predict() is True
    win2 = buf.pop_window()
    assert win2[0, 0] == 2.0 and win2[-1, 0] == 5.0


def test_extract_sliding_windows_long_and_short_sequences():
    seq_long = np.arange(35 * FEATURE_DIM, dtype=np.float32).reshape(35, FEATURE_DIM)
    wins, masks = extract_sliding_windows(seq_long, window_size=20, stride=10, include_tail=True)
    # Starts: 0, 10, 15 (tail)
    assert wins.shape == (3, 20, FEATURE_DIM)
    assert bool(np.all(masks)) is True

    seq_short = np.ones((8, FEATURE_DIM), dtype=np.float32)
    swins, smasks = extract_sliding_windows(seq_short, window_size=20, stride=10, pad_short=True)
    assert swins.shape == (1, 20, FEATURE_DIM)
    assert int(smasks[0].sum()) == 8
    assert np.all(swins[0, 8:] == 0.0)


def test_load_split_windows_and_leakage_guard(tmp_path):
    lm_dir = tmp_path / "data" / "landmarks"
    lm_dir.mkdir(parents=True)
    np.save(lm_dir / "a.npy", np.ones((40, FEATURE_DIM), dtype=np.float32))
    np.save(lm_dir / "b.npy", np.ones((15, FEATURE_DIM), dtype=np.float32))

    manifest = {
        "samples": [
            {
                "sample_id": "a",
                "signer_id": "signer_01",
                "gloss_label": "HELLO",
                "split": "train",
                "schema_version": SCHEMA_VERSION,
                "landmark_file": "data/landmarks/a.npy",
            },
            {
                "sample_id": "b",
                "signer_id": "signer_02",
                "gloss_label": "HELP",
                "split": "test",
                "schema_version": SCHEMA_VERSION,
                "landmark_file": "data/landmarks/b.npy",
            },
        ]
    }
    manifest_path = tmp_path / "data" / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    label_map = build_label_map(manifest["samples"])
    assert label_map == {"HELLO": 0, "HELP": 1}

    X_tr, y_tr, m_tr, meta_tr = load_split_windows(
        manifest_path, split="train", label_map=label_map, window_size=20, stride=10, ml_root=tmp_path
    )
    assert X_tr.shape == (3, 20, FEATURE_DIM)  # starts 0, 10, 20
    assert list(y_tr) == [0, 0, 0]
    assert m_tr.shape == (3, 20)
    assert meta_tr[0]["signer_id"] == "signer_01"

    # Introduce signer leakage -> loader must refuse!
    manifest["samples"][1]["signer_id"] = "signer_01"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Signer leakage"):
        load_split_windows(
            manifest_path, split="train", label_map=label_map, window_size=20, stride=10, ml_root=tmp_path
        )
