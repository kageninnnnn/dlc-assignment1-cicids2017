"""Training loop: AdamW + cosine annealing + class-imbalance loss + early stopping on
validation PR-AUC with best-checkpoint restoration."""
from __future__ import annotations

import copy
import os
import random
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from models import ResidualMLP, count_trainable, make_loss


def set_seed(seed: int):
    """Seed every random number generator used in training (Python, NumPy, PyTorch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class MLPConfig:
    """Hyper-parameters of one MLP training run (lr, weight_decay and loss are tuned on validation)."""
    lr: float = 1e-3            # initial AdamW learning rate
    weight_decay: float = 1e-4  # AdamW decoupled weight decay (L2-type regularisation)
    loss: str = "wbce"          # "wbce" (BCEWithLogits, pos_weight=N_neg/N_pos) or "focal"
    width: int = 128            # width of the residual stream
    n_blocks: int = 2           # number of residual blocks
    bottleneck: int = 32        # width of the bottleneck layer in the head
    dropout: float = 0.2        # dropout probability
    batch_size: int = 4096      # flows per optimisation step
    max_epochs: int = 30        # upper limit; early stopping usually ends training earlier
    patience: int = 5           # epochs without validation improvement before stopping
    min_delta: float = 1e-5     # smallest PR-AUC gain that counts as an improvement


@dataclass
class TrainResult:
    """Everything a training run returns: the restored best model plus its learning history."""
    model: torch.nn.Module
    history: list = field(default_factory=list)   # one dict per epoch (losses, val PR-AUC, lr, time)
    best_epoch: int = -1
    best_val_pr_auc: float = float("nan")
    train_time_s: float = float("nan")
    n_params: int = 0


@torch.no_grad()
def predict_proba(model: torch.nn.Module, X: np.ndarray, batch: int = 16384) -> np.ndarray:
    """P(attack) for every row of X, scored in batches to bound memory (no gradients)."""
    model.eval()                       # inference mode: dropout off, BatchNorm uses running statistics
    out = []
    Xt = torch.from_numpy(X)
    for i in range(0, len(Xt), batch):
        out.append(torch.sigmoid(model(Xt[i:i + batch])))   # logit -> probability
    return torch.cat(out).numpy()


def train_mlp(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, yva: np.ndarray, cfg: MLPConfig,
              seed: int = 42, ckpt_path: str | None = None, verbose: bool = True) -> TrainResult:
    """Train one ResidualMLP on TRAIN; monitor VALIDATION PR-AUC after every epoch; stop after
    cfg.patience epochs without improvement and restore (and optionally save) the best weights."""
    set_seed(seed)
    model = ResidualMLP(Xtr.shape[1], cfg.width, cfg.n_blocks, 2, cfg.bottleneck, cfg.dropout)
    # pos_weight = benign / attack ratio on TRAIN (about 7.14), used by the weighted BCE loss
    pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    crit = make_loss(cfg.loss, pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # cosine annealing over the whole run, stepped once per batch, down to 1% of the initial lr
    steps_per_epoch = int(np.ceil(len(Xtr) / cfg.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.max_epochs * steps_per_epoch, eta_min=cfg.lr * 0.01)

    # NumPy -> torch tensors (inputs are float32 already; labels are converted to float for BCE)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32))
    Xv, yv_t = torch.from_numpy(Xva), torch.from_numpy(yva.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)          # seeded shuffling -> reproducible batches
    # early-stopping state: best weights, best validation PR-AUC, its epoch, epochs without improvement
    best_state, best_score, best_epoch, bad = None, -np.inf, -1, 0
    history = []
    t0 = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        # ---- one epoch of mini-batch training ----
        model.train()                                   # dropout on, BatchNorm updates statistics
        perm = torch.randperm(len(Xt), generator=gen)   # new random order of the training flows
        tot, n = 0.0, 0
        for i in range(0, len(perm), cfg.batch_size):
            idx = perm[i:i + cfg.batch_size]
            xb, yb = Xt[idx], yt[idx]
            opt.zero_grad(set_to_none=True)             # reset gradients from the previous step
            loss = crit(model(xb), yb)                  # forward pass + loss
            loss.backward()                             # back-propagation
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # guard against exploding gradients
            opt.step()                                  # AdamW parameter update
            sched.step()                                # advance the cosine learning-rate schedule
            tot += loss.item() * len(idx)               # accumulate for the epoch-average train loss
            n += len(idx)
        # ---- validation (loss with the same criterion + PR-AUC) ----
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(Xv[j:j + 16384]) for j in range(0, len(Xv), 16384)])
            val_loss = crit(logits, yv_t).item()
            val_p = torch.sigmoid(logits).numpy()
        val_ap = average_precision_score(yva, val_p)    # validation PR-AUC = early-stopping criterion
        history.append({"epoch": epoch, "train_loss": tot / n, "val_loss": val_loss, "val_pr_auc": val_ap,
                        "lr": opt.param_groups[0]["lr"], "elapsed_s": time.perf_counter() - t0})
        if verbose:
            print(f"  ep {epoch:02d} train_loss {tot / n:.5f} val_loss {val_loss:.5f} val_PR-AUC {val_ap:.5f}")
        # ---- early stopping with checkpointing ----
        if val_ap > best_score + cfg.min_delta:         # improvement: remember these weights
            best_score, best_epoch, bad = val_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            if ckpt_path:
                torch.save(best_state, ckpt_path)       # checkpoint on disk (results/checkpoints)
        else:                                           # no improvement: count towards patience
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop at epoch {epoch} (best epoch {best_epoch}, val PR-AUC {best_score:.5f})")
                break
    train_time = time.perf_counter() - t0               # wall-clock training time in seconds
    model.load_state_dict(best_state)  # restore the best checkpoint
    return TrainResult(model, history, best_epoch, best_score, train_time, count_trainable(model))
