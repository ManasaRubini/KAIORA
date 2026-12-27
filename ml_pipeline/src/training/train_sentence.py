"""Continuous sentence-level ISL training & evaluation on ISL-CSLTR (258-dim Holistic).

Schema isolation guarantee:
- Saves checkpoints under `ml_pipeline/models/sentence/<arch>/v0.1.0-csltr/` with
  `schema_version = "isl-csltr-holistic-258"` and `input_dim = 258`, keeping them
  strictly separated from Kaiora's `217`-dim webcam models (`kaiora-lm-v1`).
- Never fabricates metrics; reports Top-1, Top-5, Macro P/R/F1, train/test gap, and
  measured CPU latency on held-out continuous sentence clips.

Usage:
    python src/training/train_sentence.py --arch gru
    python src/training/train_sentence.py --arch lstm
    python src/training/train_sentence.py --arch transformer
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.evaluation.metrics import measure_single_window_latency_ms
from src.training.models import build_model

SENTENCE_SCHEMA_VERSION = "isl-csltr-holistic-258"
SENTENCE_FEATURE_DIM = 258
DEFAULT_DATA_DIR = ML_ROOT / "data" / "isl_csltr_258"
DEFAULT_OUTPUT_ROOT = ML_ROOT / "models" / "sentence"

_CLASS_RE = re.compile(r"^([A-Z_]+?)(?:_[a-zA-Z0-9]+\s|_MVI_|_[a-z])")


def _extract_sentence_label(filename: str) -> str | None:
    stem = Path(filename).stem
    if stem.startswith("TAKE_CARE_OF_YOURSELF_"):
        return "TAKE_CARE_OF_YOURSELF"
    m = re.match(r"^([A-Z_]+?)(?:_[a-z]|_MVI_|_Take)", stem)
    return m.group(1).strip("_") if m else None


def _resample_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    t = seq.shape[0]
    if t == target_len:
        return seq.astype(np.float32)
    idx = np.linspace(0, t - 1, num=target_len).round().astype(int)
    return seq[idx].astype(np.float32)


def _normalize_holistic_258(seq: np.ndarray) -> np.ndarray:
    """Shoulder-center and shoulder-width normalize a (T, 258) MediaPipe Holistic sequence.

    Layout: Pose 33x4 (0:132: x,y,z,vis), Left Hand 21x3 (132:195), Right Hand 21x3 (195:258).
    Preserves exact zeros for undetected hands and keeps pose visibility values in [0, 1].
    """
    out = seq.astype(np.float32).copy()
    for t in range(out.shape[0]):
        pose = out[t, :132].reshape(33, 4)
        l_sh = pose[11, :3]
        r_sh = pose[12, :3]
        width = float(np.linalg.norm(l_sh[:2] - r_sh[:2]))
        if not np.isfinite(width) or width < 1e-3:
            continue
        origin = ((l_sh + r_sh) * 0.5).astype(np.float32)

        pose[:, :3] = (pose[:, :3] - origin) / width
        out[t, :132] = pose.reshape(-1)

        lh = out[t, 132:195].reshape(21, 3)
        if float(np.abs(lh).sum()) > 1e-6:
            out[t, 132:195] = ((lh - origin) / width).reshape(-1)

        rh = out[t, 195:258].reshape(21, 3)
        if float(np.abs(rh).sum()) > 1e-6:
            out[t, 195:258] = ((rh - origin) / width).reshape(-1)
    return out


def _load_csltr_splits(
    data_dir: Path,
    seq_len: int = 64,
    min_clips_per_class: int = 6,
    max_raw_frames: int = 600,
    seed: int = 42,
    normalize: bool = True,
    max_classes: int = 0,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray]], dict[str, int], dict[str, Any]]:
    by_class: dict[str, list[np.ndarray]] = defaultdict(list)
    skipped_long = 0
    skipped_bad = 0

    for npy_path in sorted(data_dir.glob("*.npy")):
        label = _extract_sentence_label(npy_path.name)
        if not label:
            skipped_bad += 1
            continue
        arr = np.load(npy_path)
        if arr.ndim != 2 or arr.shape[1] != SENTENCE_FEATURE_DIM or not np.all(np.isfinite(arr)):
            skipped_bad += 1
            continue
        if arr.shape[0] > max_raw_frames:
            skipped_long += 1
            continue
        resampled = _resample_sequence(arr, seq_len)
        if normalize:
            resampled = _normalize_holistic_258(resampled)
        by_class[label].append(resampled)

    kept = {k: v for k, v in sorted(by_class.items()) if len(v) >= min_clips_per_class}
    if max_classes > 0:
        # Select most populated classes first (deterministic tie-break by name)
        top_keys = [
            k for k, _ in sorted(kept.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:max_classes]
        ]
        kept = {k: kept[k] for k in sorted(top_keys)}
    if len(kept) < 2:
        raise ValueError("Need at least 2 sentence classes meeting min_clips_per_class.")

    label_map = {label: i for i, label in enumerate(sorted(kept.keys()))}
    rng = random.Random(seed)

    splits: dict[str, tuple[list[np.ndarray], list[int]]] = {
        "train": ([], []),
        "val": ([], []),
        "test": ([], []),
    }
    for label, clips in sorted(kept.items()):
        clips_copy = list(clips)
        rng.shuffle(clips_copy)
        cls_id = label_map[label]
        # With ~6-8 clips/sentence: 1 val, 1 test, remainder train
        splits["val"][0].append(clips_copy[0])
        splits["val"][1].append(cls_id)
        splits["test"][0].append(clips_copy[1])
        splits["test"][1].append(cls_id)
        for clip in clips_copy[2:]:
            splits["train"][0].append(clip)
            splits["train"][1].append(cls_id)

    arrays = {
        k: (np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64))
        for k, (xs, ys) in splits.items()
    }
    summary = {
        "num_classes": len(label_map),
        "train_clips": int(arrays["train"][0].shape[0]),
        "val_clips": int(arrays["val"][0].shape[0]),
        "test_clips": int(arrays["test"][0].shape[0]),
        "skipped_long_gt_max": skipped_long,
        "skipped_bad": skipped_bad,
        "seq_len": seq_len,
    }
    return arrays, label_map, summary


def _augment_sentence_batch(bx: torch.Tensor) -> torch.Tensor:
    out = bx.clone()
    scales = (0.92 + 0.16 * torch.rand((out.shape[0], 1, 1), device=out.device)).to(out.dtype)
    noise = torch.randn_like(out) * 0.02
    visible = (out.abs() > 1e-6).to(out.dtype)
    out = (out * scales) + (noise * visible)
    return out


def _eval_split(
    model: nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    num_classes: int,
    device: str,
) -> dict[str, Any]:
    model.eval()
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, X.shape[0], 32):
            bx = torch.from_numpy(X[start : start + 32]).float().to(device)
            logits = model(bx)
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())
    probs = np.concatenate(probs_list, axis=0)
    top1 = np.argmax(probs, axis=1)
    top5_hits = sum(
        int(y[i] in np.argsort(probs[i])[-min(5, num_classes) :])
        for i in range(len(y))
    )
    acc1 = float(accuracy_score(y, top1))
    acc5 = float(top5_hits / max(1, len(y)))
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(
        y, top1, average="macro", zero_division=0
    )
    max_conf = probs.max(axis=1)
    ok_mask = top1 == y
    lat = measure_single_window_latency_ms(model, X[0], device=device)
    return {
        "num_clips": int(len(y)),
        "top1_accuracy": round(acc1, 4),
        "top5_accuracy": round(acc5, 4),
        "precision_macro": round(float(p_m), 4),
        "recall_macro": round(float(r_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "mean_conf_correct": round(float(max_conf[ok_mask].mean()), 4) if np.any(ok_mask) else None,
        "mean_conf_incorrect": round(float(max_conf[~ok_mask].mean()), 4) if np.any(~ok_mask) else None,
        "inference_latency": lat,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ISL-CSLTR continuous sentence model.")
    parser.add_argument("--arch", choices=["lstm", "gru", "transformer"], default="gru")
    parser.add_argument("--version", default="0.1.0-csltr")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-classes", type=int, default=0, help="0=all valid classes, or keep top N.")
    parser.add_argument("--no-normalize", action="store_true", help="Disable shoulder normalization.")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    arrays, label_map, summary = _load_csltr_splits(
        DEFAULT_DATA_DIR,
        seq_len=args.seq_len,
        seed=args.seed,
        normalize=not args.no_normalize,
        max_classes=args.max_classes,
    )
    print(f"[DATA] {json.dumps(summary)}", flush=True)

    X_tr, y_tr = arrays["train"]
    X_va, y_va = arrays["val"]
    X_te, y_te = arrays["test"]

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr).float(), torch.from_numpy(y_tr).long()),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = build_model(
        architecture=args.arch,
        input_dim=SENTENCE_FEATURE_DIM,
        num_classes=len(label_map),
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=True,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best_loss = float("inf")
    best_epoch = 0
    no_imp = 0
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bx, by in loader:
            bx, by = _augment_sentence_batch(bx.to(device)), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(torch.from_numpy(X_va).float().to(device))
            va_loss = float(criterion(va_logits, torch.from_numpy(y_va).long().to(device)).item())
        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_epoch = epoch
            no_imp = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
        if no_imp >= args.patience:
            print(f"[EARLY-STOP] arch={args.arch} ep={epoch} best_ep={best_epoch} best_val_loss={best_loss:.4f}", flush=True)
            break

    model.load_state_dict(best_state)
    metrics = {
        "evaluation_mode": "clip_level_unverified_signers",
        "dataset_summary": summary,
        "train": _eval_split(model, X_tr, y_tr, len(label_map), device),
        "val": _eval_split(model, X_va, y_va, len(label_map), device),
        "test_clip_level": _eval_split(model, X_te, y_te, len(label_map), device),
    }

    out_dir = DEFAULT_OUTPUT_ROOT / args.arch / f"v{args.version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "weights.pt")
    metadata = {
        "model_id": f"kaiora-isl-csltr-{args.arch}",
        "model_version": args.version,
        "architecture": args.arch,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_spec": {
            "schema_version": SENTENCE_SCHEMA_VERSION,
            "input_dim": SENTENCE_FEATURE_DIM,
            "window_size": args.seq_len,
        },
        "vocabulary": {"num_classes": len(label_map), "label_map": label_map},
        "training_config": vars(args),
        "dataset_ref": "axijit/isl_csltr_extracted_features (ISL-CSLTR, CC BY 4.0)",
        "metrics": metrics,
        "validated": False,
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"[SAVED] {out_dir}", flush=True)
    print(json.dumps({k: metrics[k] for k in ("train", "val", "test_clip_level")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
