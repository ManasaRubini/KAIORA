"""Lightweight local model version tracking and safe checkpoint loading.

Saves weights + `model_metadata.json` together and refuses to load checkpoints
whose landmark schema version or input feature dimension does not match Kaiora.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from src.landmarks.schema import FEATURE_DIM, SCHEMA_VERSION
from src.training.models import build_model

WEIGHTS_FILENAME = "weights.pt"
METADATA_FILENAME = "model_metadata.json"


def save_versioned_model(
    model: torch.nn.Module,
    model_dir: Path | str,
    model_id: str,
    version: str,
    architecture: str,
    training_config: dict[str, Any],
    label_map: dict[str, int],
    dataset_ref: str,
    metrics: dict[str, Any] | None = None,
    validated: bool = False,
) -> Path:
    """Save model state dict and validated metadata manifest to `model_dir`."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weights_path = out_dir / WEIGHTS_FILENAME
    meta_path = out_dir / METADATA_FILENAME

    torch.save(model.state_dict(), weights_path)

    metadata = {
        "model_id": model_id,
        "model_version": version,
        "architecture": architecture.strip().lower(),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_spec": {
            "schema_version": SCHEMA_VERSION,
            "input_dim": int(training_config.get("input_dim", FEATURE_DIM)),
            "window_size": int(training_config.get("window_size", 30)),
        },
        "vocabulary": {
            "num_classes": len(label_map),
            "label_map": label_map,
        },
        "training_config": training_config,
        "dataset_ref": dataset_ref,
        "metrics": metrics,
        "validated": bool(validated),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_dir


def load_versioned_model(
    model_dir: Path | str,
    device: str = "cpu",
    expected_schema: str = SCHEMA_VERSION,
    expected_input_dim: int = FEATURE_DIM,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a versioned model after validating schema and input dimensionality."""
    directory = Path(model_dir)
    meta_path = directory / METADATA_FILENAME
    weights_path = directory / WEIGHTS_FILENAME

    if not meta_path.exists():
        raise FileNotFoundError(f"Missing model metadata file: {meta_path}")
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing model weights file: {weights_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    input_spec = metadata.get("input_spec", {})
    schema = input_spec.get("schema_version")
    input_dim = input_spec.get("input_dim")

    if schema != expected_schema:
        raise ValueError(
            f"Incompatible model schema_version {schema!r} (expected {expected_schema!r})."
        )
    if input_dim != expected_input_dim:
        raise ValueError(
            f"Incompatible model input_dim {input_dim!r} (expected {expected_input_dim!r})."
        )

    cfg = metadata["training_config"]
    vocab = metadata["vocabulary"]
    model = build_model(
        architecture=metadata["architecture"],
        input_dim=int(input_dim),
        num_classes=int(vocab["num_classes"]),
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        num_layers=int(cfg.get("num_layers", 2)),
        dropout=float(cfg.get("dropout", 0.3)),
        bidirectional=bool(cfg.get("bidirectional", True)),
    )
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, metadata


def list_model_versions(models_root: Path | str) -> list[dict[str, Any]]:
    """Return metadata records for all local versioned models under `models_root`."""
    root = Path(models_root)
    if not root.exists():
        return []
    records: list[dict[str, Any]] = []
    for meta_file in sorted(root.rglob(METADATA_FILENAME)):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            meta["_path"] = str(meta_file.parent)
            records.append(meta)
        except Exception:
            continue
    return sorted(records, key=lambda r: r.get("created_at_utc", ""), reverse=True)
