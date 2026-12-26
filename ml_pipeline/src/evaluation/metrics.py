"""Honest evaluation metrics, confusion matrix, and inference latency measurement."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def measure_single_window_latency_ms(
    model: torch.nn.Module,
    sample_x: np.ndarray,
    sample_mask: np.ndarray | None = None,
    device: str = "cpu",
    runs: int = 20,
    warmup: int = 3,
) -> dict[str, float]:
    """Measure real single-window inference latency in milliseconds."""
    model.eval()
    x_t = torch.from_numpy(sample_x[np.newaxis, ...]).float().to(device)
    m_t = (
        torch.from_numpy(sample_mask[np.newaxis, ...]).bool().to(device)
        if sample_mask is not None
        else None
    )

    with torch.no_grad():
        for _ in range(max(0, warmup)):
            _ = model(x_t, valid_mask=m_t)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

        timings_ms: list[float] = []
        for _ in range(max(1, runs)):
            start = time.perf_counter()
            _ = model(x_t, valid_mask=m_t)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            timings_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.array(timings_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "runs": int(len(arr)),
    }


def evaluate_model(
    model: torch.nn.Module,
    X: np.ndarray,
    y: np.ndarray,
    masks: np.ndarray | None,
    label_map: dict[str, int],
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate a sequence classifier on `(X, y)` and return measured metrics only."""
    if X.shape[0] == 0:
        return {"num_windows": 0, "skipped": True, "reason": "empty_split"}

    model.eval()
    ordered_labels = [lbl for lbl, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    class_indices = list(range(len(ordered_labels)))

    probs_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            end = start + batch_size
            bx = torch.from_numpy(X[start:end]).float().to(device)
            bm = (
                torch.from_numpy(masks[start:end]).bool().to(device)
                if masks is not None
                else None
            )
            logits = model(bx, valid_mask=bm)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            probs_chunks.append(probs)

    all_probs = np.concatenate(probs_chunks, axis=0)
    preds = np.argmax(all_probs, axis=1)
    max_conf = np.max(all_probs, axis=1)

    accuracy = float(accuracy_score(y, preds))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y, preds, labels=class_indices, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y, preds, labels=class_indices, average="weighted", zero_division=0
    )
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y, preds, labels=class_indices, average=None, zero_division=0
    )
    cm = confusion_matrix(y, preds, labels=class_indices)

    correct_mask = preds == y
    incorrect_mask = ~correct_mask

    per_class = {
        ordered_labels[i]: {
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(sup_cls[i]),
        }
        for i in class_indices
    }

    latency = measure_single_window_latency_ms(
        model,
        sample_x=X[0],
        sample_mask=masks[0] if masks is not None else None,
        device=device,
    )

    return {
        "num_windows": int(X.shape[0]),
        "device": device,
        "accuracy": round(accuracy, 4),
        "precision_macro": round(float(p_macro), 4),
        "recall_macro": round(float(r_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(p_weighted), 4),
        "recall_weighted": round(float(r_weighted), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "labels": ordered_labels,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "mean_conf_correct": (
            round(float(np.mean(max_conf[correct_mask])), 4) if np.any(correct_mask) else None
        ),
        "mean_conf_incorrect": (
            round(float(np.mean(max_conf[incorrect_mask])), 4)
            if np.any(incorrect_mask)
            else None
        ),
        "inference_latency": latency,
    }
