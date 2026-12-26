"""Signer-independent dataset splitting utilities (prevents train/test leakage)."""

from __future__ import annotations

import random
from typing import Any


def assign_signer_splits(
    samples: list[dict[str, Any]],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[str]]:
    """Assign each sample's `split` ('train'|'val'|'test') strictly by signer_id.

    Ensures no signer appears in more than one split so evaluation honestly measures
    signer-independent generalization.
    """
    if not samples:
        raise ValueError("Cannot split an empty sample list.")
    if not (0.0 < train_ratio < 1.0) or not (0.0 <= val_ratio < 1.0):
        raise ValueError("Ratios must satisfy 0 < train_ratio < 1 and 0 <= val_ratio < 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be strictly less than 1.0.")

    signer_ids = sorted({str(s["signer_id"]).strip() for s in samples if s.get("signer_id")})
    if len(signer_ids) < 2:
        raise ValueError(
            "Signer-independent splitting requires at least 2 distinct signers "
            f"(found {len(signer_ids)}). Collect data from more signers or mark "
            "evaluation explicitly as signer-dependent."
        )

    rng = random.Random(seed)
    rng.shuffle(signer_ids)

    n = len(signer_ids)
    n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
    n_val = 0 if n == 2 else max(1, round(n * val_ratio))
    n_train = n - n_test - n_val
    if n_train < 1:
        n_train = 1
        if n_val > 0:
            n_val -= 1
        else:
            n_test = max(1, n - n_train)

    train_signers = sorted(signer_ids[:n_train])
    val_signers = sorted(signer_ids[n_train : n_train + n_val])
    test_signers = sorted(signer_ids[n_train + n_val :])

    signer_to_split = {s: "train" for s in train_signers}
    signer_to_split.update({s: "val" for s in val_signers})
    signer_to_split.update({s: "test" for s in test_signers})

    for sample in samples:
        sid = str(sample.get("signer_id", "")).strip()
        if sid not in signer_to_split:
            raise ValueError(f"Sample {sample.get('sample_id')} is missing signer_id.")
        sample["split"] = signer_to_split[sid]

    return {
        "train": train_signers,
        "val": val_signers,
        "test": test_signers,
    }


def verify_no_signer_leakage(samples: list[dict[str, Any]]) -> bool:
    """Return True if train/val/test sets share zero signer_ids."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sample in samples:
        split = sample.get("split")
        sid = str(sample.get("signer_id", "")).strip()
        if split in by_split and sid:
            by_split[split].add(sid)

    if by_split["train"] & by_split["val"]:
        return False
    if by_split["train"] & by_split["test"]:
        return False
    if by_split["val"] & by_split["test"]:
        return False
    return True
