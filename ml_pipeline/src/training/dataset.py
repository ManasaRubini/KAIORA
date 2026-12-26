"""Leak-free sliding-window dataset loader backed by dataset_manifest.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.inference.sequence_buffer import extract_sliding_windows
from src.landmarks.schema import FEATURE_DIM, SCHEMA_VERSION
from src.landmarks.splits import verify_no_signer_leakage


def load_manifest(manifest_path: Path | str) -> dict[str, Any]:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset manifest not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_label_map(
    samples: list[dict[str, Any]],
    allowed_labels: list[str] | None = None,
) -> dict[str, int]:
    """Create a deterministic sorted gloss_label -> class_id mapping."""
    if allowed_labels is not None:
        labels = sorted({str(lbl).strip().upper() for lbl in allowed_labels if str(lbl).strip()})
    else:
        labels = sorted(
            {
                str(s.get("gloss_label", "")).strip().upper()
                for s in samples
                if str(s.get("gloss_label", "")).strip()
            }
        )
    if not labels:
        raise ValueError("Cannot build label map from an empty vocabulary.")
    return {label: idx for idx, label in enumerate(labels)}


def load_split_windows(
    manifest_path: Path | str,
    split: str,
    label_map: dict[str, int],
    window_size: int = 30,
    stride: int = 10,
    ml_root: Path | str | None = None,
    require_no_leakage: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load sliding windows for one split ('train'|'val'|'test').

    Enforces schema compatibility (`kaiora-lm-v1`, `feature_dim == 217`) and
    verifies zero signer leakage across splits unless explicitly disabled.
    """
    manifest = load_manifest(manifest_path)
    all_samples = manifest.get("samples", [])
    if require_no_leakage and not verify_no_signer_leakage(all_samples):
        raise ValueError(
            "Signer leakage detected across train/val/test splits in manifest. "
            "Re-run assign_signer_splits() before training."
        )

    root = Path(ml_root) if ml_root is not None else Path(manifest_path).resolve().parents[1]
    windows_list: list[np.ndarray] = []
    masks_list: list[np.ndarray] = []
    labels_list: list[int] = []
    meta_list: list[dict[str, Any]] = []

    for sample in all_samples:
        if sample.get("split") != split:
            continue
        label = str(sample.get("gloss_label", "")).strip().upper()
        if label not in label_map:
            continue

        sample_schema = sample.get("schema_version")
        if sample_schema is not None and sample_schema != SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible schema_version {sample_schema!r} in sample "
                f"{sample.get('sample_id')} (expected {SCHEMA_VERSION!r})."
            )

        lm_rel = sample.get("landmark_file")
        if not lm_rel:
            raise ValueError(f"Sample {sample.get('sample_id')} is missing landmark_file.")
        lm_path = Path(lm_rel)
        if not lm_path.is_absolute():
            lm_path = root / lm_path
        if not lm_path.exists():
            raise FileNotFoundError(f"Landmark file not found: {lm_path}")

        seq = np.load(lm_path)
        if seq.ndim != 2 or seq.shape[1] != FEATURE_DIM:
            raise ValueError(
                f"Sample {sample.get('sample_id')} has shape {seq.shape}; "
                f"expected (T, {FEATURE_DIM})."
            )
        if not np.all(np.isfinite(seq)):
            raise ValueError(f"Sample {sample.get('sample_id')} contains NaN/Inf values.")

        wins, masks = extract_sliding_windows(
            seq,
            window_size=window_size,
            stride=stride,
            pad_short=True,
            include_tail=True,
        )
        for i in range(wins.shape[0]):
            windows_list.append(wins[i])
            masks_list.append(masks[i])
            labels_list.append(label_map[label])
            meta_list.append(
                {
                    "sample_id": sample.get("sample_id"),
                    "signer_id": sample.get("signer_id"),
                    "gloss_label": label,
                    "window_index": i,
                }
            )

    if not windows_list:
        return (
            np.zeros((0, window_size, FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, window_size), dtype=bool),
            [],
        )

    return (
        np.stack(windows_list, axis=0).astype(np.float32),
        np.array(labels_list, dtype=np.int64),
        np.stack(masks_list, axis=0).astype(bool),
        meta_list,
    )


def create_torch_dataset(X: np.ndarray, y: np.ndarray, masks: np.ndarray | None = None):
    """Wrap NumPy window arrays into a PyTorch Dataset (lazy torch import)."""
    import torch
    from torch.utils.data import Dataset

    class _LandmarkWindowDataset(Dataset):
        def __init__(self) -> None:
            self.x = torch.from_numpy(X).float()
            self.y = torch.from_numpy(y).long()
            self.masks = (
                torch.from_numpy(masks).bool()
                if masks is not None
                else torch.ones(self.x.shape[:2], dtype=torch.bool)
            )

        def __len__(self) -> int:
            return int(self.x.shape[0])

        def __getitem__(self, idx: int):
            return self.x[idx], self.y[idx], self.masks[idx]

    return _LandmarkWindowDataset()
