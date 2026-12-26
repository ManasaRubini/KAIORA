"""Unit tests for landmark quality analyzer and manifest privacy/leakage auditor."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.inspect_landmarks import analyze_sequence, audit_manifest
from src.landmarks.schema import FEATURE_DIM, PRESENCE_SLICE, RIGHT_HAND_SLICE


def test_analyze_sequence_reports_coverage_and_motion():
    seq = np.zeros((20, FEATURE_DIM), dtype=np.float32)
    seq[:, PRESENCE_SLICE.start + 1] = 1.0  # Right hand visible all frames
    seq[:, PRESENCE_SLICE.start + 2] = 1.0  # Pose visible all frames
    # Inject clear movement peak at frame 10
    seq[10, RIGHT_HAND_SLICE.start] = 2.0

    stats = analyze_sequence(seq)
    assert stats["num_frames"] == 20
    assert stats["feature_dim"] == 217
    assert stats["all_finite"] is True
    assert stats["right_hand_pct"] == 100.0
    assert stats["left_hand_pct"] == 0.0
    assert stats["peak_motion_frame"] == 10
    assert stats["max_hand_motion"] > 0.0
    assert stats["warnings"] == []


def test_analyze_sequence_warns_on_short_low_visibility_sample():
    seq = np.zeros((5, FEATURE_DIM), dtype=np.float32)
    stats = analyze_sequence(seq)
    assert len(stats["warnings"]) == 2


def test_audit_manifest_checks_privacy_and_leakage(tmp_path):
    manifest = {
        "samples": [
            {
                "sample_id": "s1",
                "signer_id": "signer_01",
                "gloss_label": "HELLO",
                "split": "train",
                "signer_consent_verified": True,
                "raw_video_retained": False,
                "reviewer_validated": False,
            },
            {
                "sample_id": "s2",
                "signer_id": "signer_02",
                "gloss_label": "HELP",
                "split": "test",
                "signer_consent_verified": True,
                "raw_video_retained": False,
                "reviewer_validated": True,
            },
        ]
    }
    manifest_file = tmp_path / "dataset_manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    audit = audit_manifest(manifest_file)
    assert audit["total_samples"] == 2
    assert audit["unique_classes"] == 2
    assert audit["unique_signers"] == 2
    assert audit["no_signer_leakage"] is True
    assert audit["raw_video_retained_count"] == 0
    assert audit["unconsented_count"] == 0
    assert audit["reviewer_validated_count"] == 1
