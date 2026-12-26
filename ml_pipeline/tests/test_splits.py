"""Unit tests for leak-free signer-independent dataset splitting."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ML_ROOT = Path(__file__).resolve().parents[1]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.landmarks.splits import assign_signer_splits, verify_no_signer_leakage


def _make_samples(signers: list[str], per_signer: int = 3) -> list[dict]:
    samples = []
    for sid in signers:
        for i in range(per_signer):
            samples.append(
                {
                    "sample_id": f"{sid}_{i}",
                    "signer_id": sid,
                    "gloss_label": "HELLO",
                    "split": "unassigned",
                }
            )
    return samples


def test_signer_splits_have_zero_leakage():
    samples = _make_samples([f"signer_{i:02d}" for i in range(6)])
    split_map = assign_signer_splits(samples, seed=7)

    assert len(split_map["train"]) >= 1
    assert len(split_map["val"]) >= 1
    assert len(split_map["test"]) >= 1
    assert verify_no_signer_leakage(samples) is True


def test_single_signer_raises_value_error():
    samples = _make_samples(["signer_01"], per_signer=5)
    with pytest.raises(ValueError, match="at least 2 distinct signers"):
        assign_signer_splits(samples)


def test_detects_leakage_when_signer_in_two_splits():
    samples = [
        {"sample_id": "a", "signer_id": "s1", "split": "train"},
        {"sample_id": "b", "signer_id": "s1", "split": "test"},
    ]
    assert verify_no_signer_leakage(samples) is False
