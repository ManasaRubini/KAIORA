"""Continuous Sign Language Recognition (CSLR) baseline using PyTorch CTCLoss.

Uses word tokens from ISL-CSLTR sentence labels as **proxy CTC targets** so words
like YOU, ME, HELP, PLEASE, NOT, TODAY are shared across multiple sentences instead
of treating 98 sentences as unrelated rigid classes.

Honest linguistic note:
  English word tokens from filenames are proxy targets — NOT linguistically
  annotated ISL gloss order. Replace with true ISL gloss annotations when available.

Schema isolation:
  Saved under `ml_pipeline/models/sentence_ctc/<arch>/v0.1.0-ctc/` with
  `schema_version = "isl-csltr-holistic-258"`.

Usage:
    python src/training/train_ctc.py --arch lstm
    python src/training/train_ctc.py --arch transformer
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

from src.evaluation.metrics import measure_single_window_latency_ms
from src.training.train_sentence import (
    DEFAULT_DATA_DIR,
    SENTENCE_FEATURE_DIM,
    SENTENCE_SCHEMA_VERSION,
    _augment_sentence_batch,
    _extract_sentence_label,
    _normalize_holistic_258,
    _resample_sequence,
)

BLANK_ID = 0
OUTPUT_ROOT = ML_ROOT / "models" / "sentence_ctc"


class CTCEncoderModel(nn.Module):
    """Frame-level sequence encoder outputting CTC logits `(T, B, vocab_size)`."""

    def __init__(
        self,
        architecture: str,
        input_dim: int,
        vocab_size: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
        max_len: int = 128,
    ) -> None:
        super().__init__()
        self.architecture = architecture.lower()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        if self.architecture in {"lstm", "gru"}:
            rnn_cls = nn.LSTM if self.architecture == "lstm" else nn.GRU
            self.rnn = rnn_cls(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True,
            )
            out_dim = hidden_dim * 2
        elif self.architecture == "transformer":
            num_heads = 4
            if hidden_dim % num_heads != 0:
                hidden_dim = ((hidden_dim + num_heads - 1) // num_heads) * num_heads
            self.pos_emb = nn.Parameter(torch.randn(1, max_len, hidden_dim) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                enc_layer, num_layers=num_layers, enable_nested_tensor=False
            )
            out_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported architecture: {architecture!r}")

        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, vocab_size),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Return log-probabilities `(T, B, vocab_size)` ready for `nn.CTCLoss`."""
        _ = valid_mask
        h = self.input_proj(x)
        if self.architecture in {"lstm", "gru"}:
            h, _ = self.rnn(h)
        else:
            h = self.encoder(h + self.pos_emb[:, : h.shape[1], :])
        logits = self.head(h)  # (B, T, V)
        return logits.transpose(0, 1).log_softmax(dim=-1)  # (T, B, V)


def _levenshtein(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def _greedy_ctc_decode(log_probs_tbv: torch.Tensor, id_to_word: dict[int, str]) -> list[list[str]]:
    preds = log_probs_tbv.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
    decoded: list[list[str]] = []
    for seq in preds:
        words: list[str] = []
        prev = BLANK_ID
        for idx in seq:
            if idx != BLANK_ID and idx != prev:
                words.append(id_to_word.get(idx, "<UNK>"))
            prev = idx
        decoded.append(words)
    return decoded


def _load_ctc_dataset(
    data_dir: Path,
    seq_len: int = 64,
    min_clips_per_sentence: int = 6,
    max_raw_frames: int = 600,
    seed: int = 42,
):
    by_sentence: dict[str, list[np.ndarray]] = defaultdict(list)
    for npy_path in sorted(data_dir.glob("*.npy")):
        label = _extract_sentence_label(npy_path.name)
        if not label:
            continue
        arr = np.load(npy_path)
        if arr.ndim != 2 or arr.shape[1] != SENTENCE_FEATURE_DIM or not np.all(np.isfinite(arr)):
            continue
        if arr.shape[0] > max_raw_frames:
            continue
        normed = _normalize_holistic_258(_resample_sequence(arr, seq_len))
        by_sentence[label].append(normed)

    kept = {k: v for k, v in sorted(by_sentence.items()) if len(v) >= min_clips_per_sentence}
    vocab_words = sorted({w for sent in kept.keys() for w in sent.split("_") if w})
    word_to_id = {w: i + 1 for i, w in enumerate(vocab_words)}  # 0 reserved for <BLANK>
    id_to_word = {i: w for w, i in word_to_id.items()}

    rng = random.Random(seed)
    splits: dict[str, list[tuple[np.ndarray, list[str]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    for sent, clips in sorted(kept.items()):
        words = [w for w in sent.split("_") if w]
        c_list = list(clips)
        rng.shuffle(c_list)
        splits["val"].append((c_list[0], words))
        splits["test"].append((c_list[1], words))
        for c in c_list[2:]:
            splits["train"].append((c, words))

    return splits, word_to_id, id_to_word, len(kept)


def _evaluate_ctc(
    model: CTCEncoderModel,
    items: list[tuple[np.ndarray, list[str]]],
    id_to_word: dict[int, str],
    device: str,
    show_examples: int = 0,
) -> dict[str, Any]:
    model.eval()
    total_edits = 0
    total_ref_words = 0
    exact_matches = 0
    non_empty_preds = 0
    examples: list[dict[str, str]] = []

    with torch.no_grad():
        for start in range(0, len(items), 32):
            batch = items[start : start + 32]
            bx = torch.from_numpy(np.stack([x for x, _ in batch], axis=0)).float().to(device)
            lp = model(bx)
            hyps = _greedy_ctc_decode(lp, id_to_word)
            for (_, ref_words), hyp_words in zip(batch, hyps):
                total_edits += _levenshtein(ref_words, hyp_words)
                total_ref_words += len(ref_words)
                if hyp_words == ref_words:
                    exact_matches += 1
                if hyp_words:
                    non_empty_preds += 1
                if len(examples) < show_examples:
                    examples.append(
                        {"true": " ".join(ref_words), "pred": " ".join(hyp_words) or "<empty>"}
                    )

    wer = float(total_edits / max(1, total_ref_words))
    word_acc = float(1.0 - min(1.0, wer))
    lat = measure_single_window_latency_ms(model, items[0][0], device=device)
    result: dict[str, Any] = {
        "num_clips": len(items),
        "wer": round(wer, 4),
        "word_accuracy_approx": round(word_acc, 4),
        "exact_sentence_match": round(exact_matches / max(1, len(items)), 4),
        "non_empty_rate": round(non_empty_preds / max(1, len(items)), 4),
        "inference_latency": lat,
    }
    if show_examples > 0:
        result["sample_predictions"] = examples
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Train ISL-CSLTR CTC continuous word decoder.")
    parser.add_argument("--arch", choices=["lstm", "gru", "transformer"], default="lstm")
    parser.add_argument("--version", default="0.1.0-ctc")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.30)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=18)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    splits, word_to_id, id_to_word, num_sentences = _load_ctc_dataset(
        DEFAULT_DATA_DIR, seq_len=args.seq_len, seed=args.seed
    )
    vocab_size = len(word_to_id) + 1  # +1 for <BLANK>
    print(
        f"[CTC-DATA] sentences={num_sentences} unique_words={len(word_to_id)} "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}",
        flush=True,
    )

    model = CTCEncoderModel(
        architecture=args.arch,
        input_dim=SENTENCE_FEATURE_DIM,
        vocab_size=vocab_size,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    ctc_loss = nn.CTCLoss(blank=BLANK_ID, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    def _compute_loss(items: list[tuple[np.ndarray, list[str]]], augment: bool) -> torch.Tensor:
        bx = torch.from_numpy(np.stack([x for x, _ in items], axis=0)).float().to(device)
        if augment:
            bx = _augment_sentence_batch(bx)
        log_probs = model(bx)  # (T, B, V)
        t_len, b_len = log_probs.shape[0], log_probs.shape[1]
        input_lengths = torch.full((b_len,), t_len, dtype=torch.long, device=device)
        target_ids = [word_to_id[w] for _, words in items for w in words]
        targets = torch.tensor(target_ids, dtype=torch.long, device=device)
        target_lengths = torch.tensor([len(words) for _, words in items], dtype=torch.long, device=device)
        return ctc_loss(log_probs, targets, input_lengths, target_lengths)

    best_val_loss = float("inf")
    best_ep = 0
    no_imp = 0
    best_state = copy.deepcopy(model.state_dict())
    train_items = list(splits["train"])

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_items)
        for start in range(0, len(train_items), args.batch_size):
            batch = train_items[start : start + args.batch_size]
            optimizer.zero_grad()
            loss = _compute_loss(batch, augment=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(_compute_loss(splits["val"], augment=False).item())
        if va_loss < best_val_loss - 1e-4:
            best_val_loss = va_loss
            best_ep = epoch
            no_imp = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            no_imp += 1
        if no_imp >= args.patience:
            print(f"[EARLY-STOP] arch={args.arch} ep={epoch} best_ep={best_ep} best_val_loss={best_val_loss:.4f}", flush=True)
            break

    model.load_state_dict(best_state)
    metrics = {
        "evaluation_mode": "clip_level_unverified_signers",
        "target_type": "english_word_proxy_targets_not_true_isl_glosses",
        "num_sentences": num_sentences,
        "unique_words": len(word_to_id),
        "best_val_loss": round(best_val_loss, 4),
        "train": _evaluate_ctc(model, splits["train"], id_to_word, device),
        "val": _evaluate_ctc(model, splits["val"], id_to_word, device),
        "test_clip_level": _evaluate_ctc(model, splits["test"], id_to_word, device, show_examples=10),
    }

    out_dir = OUTPUT_ROOT / args.arch / f"v{args.version}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "weights.pt")
    metadata = {
        "model_id": f"kaiora-isl-csltr-ctc-{args.arch}",
        "model_version": args.version,
        "architecture": f"{args.arch}_ctc",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_spec": {
            "schema_version": SENTENCE_SCHEMA_VERSION,
            "input_dim": SENTENCE_FEATURE_DIM,
            "window_size": args.seq_len,
        },
        "vocabulary": {"num_classes": vocab_size, "word_to_id": word_to_id},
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
