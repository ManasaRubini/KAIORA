"""Train and honestly evaluate LSTM or GRU ISL sequence classifiers.

Usage:
    python src/training/train.py --manifest data/dataset_manifest.json --arch lstm --version 0.1.0
    python src/training/train.py --manifest data/dataset_manifest.json --arch gru --version 0.1.0
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.evaluation.metrics import evaluate_model
from src.landmarks.schema import (
    FACE_SLICE,
    FEATURE_DIM,
    LEFT_HAND_SLICE,
    POSE_SLICE,
    PRESENCE_SLICE,
    RIGHT_HAND_SLICE,
)
from src.training.dataset import (
    build_label_map,
    create_torch_dataset,
    load_manifest,
    load_split_windows,
)
from src.training.model_registry import save_versioned_model
from src.training.models import build_model


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _augment_batch(
    bx: torch.Tensor,
    bm: torch.Tensor,
    jitter_std: float = 0.02,
    scale_range: tuple[float, float] = (0.90, 1.10),
    hand_drop_prob: float = 0.10,
) -> torch.Tensor:
    """Apply lightweight train-only landmark augmentation (never used on val/test).

    Preserves exact zeros for missing landmarks and keeps presence flags strictly binary.
    """
    out = bx.clone()
    batch_size = out.shape[0]
    device = out.device

    # Isotropic coordinate scale jitter per sequence
    lo, hi = scale_range
    scales = (lo + (hi - lo) * torch.rand((batch_size, 1, 1), device=device)).to(out.dtype)
    out[:, :, : PRESENCE_SLICE.start] *= scales

    # Small Gaussian tracking-noise jitter on visible coordinate groups only
    noise = torch.randn_like(out[:, :, : PRESENCE_SLICE.start]) * jitter_std
    lh_vis = (out[:, :, PRESENCE_SLICE.start + 0] > 0.5).unsqueeze(-1) & bm.unsqueeze(-1)
    rh_vis = (out[:, :, PRESENCE_SLICE.start + 1] > 0.5).unsqueeze(-1) & bm.unsqueeze(-1)
    ps_vis = (out[:, :, PRESENCE_SLICE.start + 2] > 0.5).unsqueeze(-1) & bm.unsqueeze(-1)
    fc_vis = (out[:, :, PRESENCE_SLICE.start + 3] > 0.5).unsqueeze(-1) & bm.unsqueeze(-1)

    out[:, :, LEFT_HAND_SLICE] += noise[:, :, LEFT_HAND_SLICE] * lh_vis.to(out.dtype)
    out[:, :, RIGHT_HAND_SLICE] += noise[:, :, RIGHT_HAND_SLICE] * rh_vis.to(out.dtype)
    out[:, :, POSE_SLICE] += noise[:, :, POSE_SLICE] * ps_vis.to(out.dtype)
    out[:, :, FACE_SLICE] += noise[:, :, FACE_SLICE] * fc_vis.to(out.dtype)

    # Occasional random single-hand dropout (only when both hands are present)
    if hand_drop_prob > 0.0:
        has_both = (
            (out[:, :, PRESENCE_SLICE.start + 0] > 0.5).any(dim=1)
            & (out[:, :, PRESENCE_SLICE.start + 1] > 0.5).any(dim=1)
        )
        drop_roll = torch.rand((batch_size,), device=device) < hand_drop_prob
        drop_mask = has_both & drop_roll
        if drop_mask.any():
            pick_left = torch.rand((batch_size,), device=device) < 0.5
            dl = drop_mask & pick_left
            dr = drop_mask & ~pick_left
            if dl.any():
                out[dl, :, LEFT_HAND_SLICE] = 0.0
                out[dl, :, PRESENCE_SLICE.start + 0] = 0.0
            if dr.any():
                out[dr, :, RIGHT_HAND_SLICE] = 0.0
                out[dr, :, PRESENCE_SLICE.start + 1] = 0.0

    return out


def _compute_eval_loss(
    model: torch.nn.Module,
    criterion: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    masks: np.ndarray,
    device: str,
    batch_size: int = 32,
) -> float:
    model.eval()
    total_loss = 0.0
    total_items = 0
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            end = start + batch_size
            bx = torch.from_numpy(X[start:end]).float().to(device)
            by = torch.from_numpy(y[start:end]).long().to(device)
            bm = torch.from_numpy(masks[start:end]).bool().to(device)
            logits = model(bx, valid_mask=bm)
            loss = criterion(logits, by)
            n = int(bx.shape[0])
            total_loss += float(loss.item()) * n
            total_items += n
    return total_loss / max(1, total_items)


def train_and_evaluate(
    manifest_path: Path | str,
    architecture: str = "lstm",
    version: str = "0.1.0",
    output_root: Path | str = ML_ROOT / "models",
    window_size: int = 30,
    stride: int = 10,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.3,
    bidirectional: bool = True,
    epochs: int = 25,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.0,
    augment: bool = False,
    early_stopping_patience: int = 0,
    seed: int = 42,
    device: str | None = None,
    ml_root: Path | str | None = None,
    allow_clip_level_split: bool = False,
    mask_face: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Train one LSTM/GRU model on signer-independent (or explicitly flagged clip-level) splits."""
    _set_seed(seed)
    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    if allow_clip_level_split:
        print(
            "[WARN] --allow-clip-level-split enabled: evaluation is CLIP-LEVEL ONLY "
            "and is NOT verified signer-independent."
        )

    manifest = load_manifest(manifest_path)
    all_samples = manifest.get("samples", [])
    train_samples = [s for s in all_samples if s.get("split") == "train"]
    label_map = build_label_map(train_samples)
    if len(label_map) < 2:
        raise ValueError(
            f"Training requires at least 2 distinct classes in 'train' split "
            f"(found {list(label_map.keys())}). Record more classes and assign signer splits first."
        )

    enforce_no_leak = not allow_clip_level_split
    X_train, y_train, m_train, _ = load_split_windows(
        manifest_path, "train", label_map, window_size, stride, ml_root=ml_root,
        require_no_leakage=enforce_no_leak,
    )
    X_val, y_val, m_val, _ = load_split_windows(
        manifest_path, "val", label_map, window_size, stride, ml_root=ml_root,
        require_no_leakage=enforce_no_leak,
    )
    X_test, y_test, m_test, _ = load_split_windows(
        manifest_path, "test", label_map, window_size, stride, ml_root=ml_root,
        require_no_leakage=enforce_no_leak,
    )

    if mask_face:
        for arr in (X_train, X_val, X_test):
            if arr.shape[0] > 0:
                arr[:, :, FACE_SLICE] = 0.0
                arr[:, :, PRESENCE_SLICE.start + 3] = 0.0

    if X_train.shape[0] == 0:
        raise ValueError("Train split produced zero windows.")

    train_loader = DataLoader(
        create_torch_dataset(X_train, y_train, m_train),
        batch_size=min(batch_size, int(X_train.shape[0])),
        shuffle=True,
    )

    model = build_model(
        architecture=architecture,
        input_dim=FEATURE_DIM,
        num_classes=len(label_map),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        bidirectional=bidirectional,
    ).to(target_device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0
        for bx, by, bm in train_loader:
            bx, by, bm = bx.to(target_device), by.to(target_device), bm.to(target_device)
            if augment:
                bx = _augment_batch(bx, bm)
            optimizer.zero_grad()
            logits = model(bx, valid_mask=bm)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())
            batches += 1

        avg_train_loss = total_loss / max(1, batches)
        entry: dict[str, float] = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
        }

        if X_val.shape[0] > 0:
            val_loss = _compute_eval_loss(
                model, criterion, X_val, y_val, m_val, device=target_device
            )
            val_metrics = evaluate_model(model, X_val, y_val, m_val, label_map, device=target_device)
            entry["val_loss"] = round(val_loss, 4)
            entry["val_f1_macro"] = float(val_metrics["f1_macro"])
            entry["val_accuracy"] = float(val_metrics["accuracy"])
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improve = 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                epochs_without_improve += 1
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        history.append(entry)

        if (
            early_stopping_patience > 0
            and X_val.shape[0] > 0
            and epochs_without_improve >= early_stopping_patience
        ):
            print(
                f"[EARLY-STOP] Epoch {epoch}: val_loss did not improve for "
                f"{early_stopping_patience} epochs (best epoch={best_epoch}, "
                f"best val_loss={best_val_loss:.4f})."
            )
            break

    model.load_state_dict(best_state)

    test_key = "test_clip_level" if allow_clip_level_split else "test_signer_independent"
    metrics = {
        "evaluation_mode": "clip_level_unverified_signers" if allow_clip_level_split else "signer_independent",
        "train": evaluate_model(model, X_train, y_train, m_train, label_map, device=target_device),
        "val": evaluate_model(model, X_val, y_val, m_val, label_map, device=target_device),
        test_key: evaluate_model(
            model, X_test, y_test, m_test, label_map, device=target_device
        ),
        "history": history,
    }

    training_config = {
        "input_dim": FEATURE_DIM,
        "window_size": window_size,
        "stride": stride,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "bidirectional": bidirectional,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "augment": augment,
        "early_stopping_patience": early_stopping_patience,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "seed": seed,
        "device": target_device,
        "mask_face": mask_face,
    }

    arch_key = architecture.strip().lower()
    out_dir = Path(output_root) / arch_key / f"v{version}"
    save_versioned_model(
        model=model,
        model_dir=out_dir,
        model_id=f"kaiora-isl-{arch_key}",
        version=version,
        architecture=arch_key,
        training_config=training_config,
        label_map=label_map,
        dataset_ref=str(manifest_path),
        metrics=metrics,
        validated=False,  # Requires explicit reviewer/benchmark validation before deployment
    )
    return out_dir, metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Kaiora LSTM/GRU ISL classifier.")
    parser.add_argument("--manifest", default=str(ML_ROOT / "data" / "dataset_manifest.json"))
    parser.add_argument("--arch", choices=["lstm", "gru", "transformer"], default="lstm")
    parser.add_argument("--version", default="0.1.0")
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--stride", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--augment", action="store_true", help="Enable train-only landmark augmentation.")
    parser.add_argument("--patience", type=int, default=0, help="Early-stopping patience on val_loss (0=off).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--unidirectional", action="store_true")
    parser.add_argument(
        "--allow-clip-level-split",
        action="store_true",
        help="Allow training when dataset lacks embedded signer IDs (explicitly labeled clip-level).",
    )
    parser.add_argument(
        "--mask-face",
        action="store_true",
        help="Zero out face landmarks (indices 153:213 + flag 216) to prevent untrained noise when training videos lack face detections.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        out_dir, metrics = train_and_evaluate(
            manifest_path=args.manifest,
            architecture=args.arch,
            version=args.version,
            window_size=args.window_size,
            stride=args.stride,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            dropout=args.dropout,
            bidirectional=not args.unidirectional,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            label_smoothing=args.label_smoothing,
            augment=args.augment,
            early_stopping_patience=args.patience,
            seed=args.seed,
            allow_clip_level_split=args.allow_clip_level_split,
            mask_face=args.mask_face,
        )
        test_key = "test_clip_level" if args.allow_clip_level_split else "test_signer_independent"
        print(f"[SAVED] Model written to: {out_dir}")
        print(json.dumps({k: metrics[k] for k in ("evaluation_mode", "train", "val", test_key)}, indent=2))
        return 0
    except Exception as exc:
        print(f"[FAIL] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
