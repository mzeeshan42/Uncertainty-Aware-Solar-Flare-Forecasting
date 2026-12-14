"""Shared training loop for both the LSTM baseline and the transformer. One recipe,
AdamW, early stopping on validation log-loss -- kept simple on purpose so neither model
is favoured by an idiosyncratic schedule.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .data import Dataset


def train_model(
    model: nn.Module,
    train: Dataset,
    val: Dataset,
    max_epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 5,
    seed: int = 0,
    pos_weight: float | None = None,
    balanced_sampling: bool = False,
    weight_decay: float = 0.0,
    log_fn=print,
) -> dict:
    """pos_weight (BCEWithLogitsLoss's class-balancing term) defaults to None
    (unweighted), matching Phase 0's synthetic runs. Real, heavily-imbalanced data
    (e.g. <1% positive rate) needs it set to n_negative/n_positive on the train split,
    or the model collapses to always predicting the majority class -- standard practice
    for imbalanced binary classification, not part of the novel contribution.

    balanced_sampling draws each epoch's training indices via class-balanced sampling
    with replacement (inverse-frequency weights) instead of a plain permutation. Needed
    when positives are so rare relative to batch_size that most batches would otherwise
    contain zero positive examples regardless of pos_weight -- confirmed on real Cycle 24
    data (0.03% positive rate): pos_weight alone still collapsed to TSS=0/HSS=0, since
    pos_weight only rescales a batch's loss *if* that batch already contains a positive.
    When enabling this, leave pos_weight=None (balanced batches already fix the skew;
    stacking both would overcorrect toward predicting positive too often).
    """
    torch.manual_seed(seed)
    device = torch.device("cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pw = torch.tensor(pos_weight, dtype=torch.float32) if pos_weight is not None else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xtr = torch.tensor(train.X, device=device)
    ytr = torch.tensor(train.y, dtype=torch.float32, device=device)
    Xval = torch.tensor(val.X, device=device)
    yval = torch.tensor(val.y, dtype=torch.float32, device=device)

    n = len(Xtr)
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []
    t0 = time.time()

    sample_weights = None
    if balanced_sampling:
        class_count = np.bincount(train.y.astype(int), minlength=2).astype(np.float64)
        inv_freq = np.where(class_count > 0, 1.0 / np.maximum(class_count, 1), 0.0)
        sample_weights = torch.tensor(inv_freq[train.y.astype(int)], dtype=torch.float32)

    for epoch in range(max_epochs):
        model.train()
        perm = (
            torch.multinomial(sample_weights, n, replacement=True)
            if balanced_sampling
            else torch.randperm(n)
        )
        epoch_loss = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad()
            logits = model(Xtr[idx])
            loss = loss_fn(logits, ytr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n

        model.eval()
        with torch.no_grad():
            val_logits = model(Xval)
            val_loss = float(loss_fn(val_logits, yval))

        history.append({"epoch": epoch, "train_loss": epoch_loss, "val_loss": val_loss})
        log_fn(f"  epoch {epoch:02d}  train_loss={epoch_loss:.4f}  val_loss={val_loss:.4f}")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                log_fn(f"  early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "wall_clock_s": time.time() - t0,
    }


@torch.no_grad()
def predict_logits(model: nn.Module, ds: Dataset) -> np.ndarray:
    model.eval()
    X = torch.tensor(ds.X)
    return model(X).numpy()


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))
