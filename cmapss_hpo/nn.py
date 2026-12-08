"""Neural networks (1D-CNN, LSTM), their shared training loop and the optional
degradation-consistency loss."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def configure_determinism() -> None:
    """Prefer deterministic GPU algorithms. Operations without a deterministic version
    only warn, so nothing fails; cmapss_hpo.gpu_check measures what you actually get."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


class RULCNN(nn.Module):
    """[Conv1d -> ReLU] x n_conv_layers ('same' padding) -> flatten -> dropout -> dense -> 1."""

    def __init__(self, n_features: int, window: int, n_conv_layers: int, n_filters: int,
                 kernel_size: int, dense_units: int, dropout: float):
        super().__init__()
        layers, in_ch = [], n_features
        for _ in range(int(n_conv_layers)):
            layers += [nn.Conv1d(in_ch, int(n_filters), int(kernel_size), padding=int(kernel_size) // 2),
                       nn.ReLU()]
            in_ch = int(n_filters)
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(float(dropout)),
                                  nn.Linear(int(n_filters) * window, int(dense_units)), nn.ReLU(),
                                  nn.Linear(int(dense_units), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (batch, window, features)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class RULLSTM(nn.Module):
    """Stacked LSTM layers -> final hidden state(s) -> dropout -> dense -> 1.

    Layers are separate single-layer nn.LSTM modules with nn.Dropout between them, so every
    dropout can be switched off on its own (needed by the consistency loss) while the LSTM
    modules stay in training mode, which cuDNN requires for the backward pass."""

    def __init__(self, n_features: int, n_layers: int, hidden_size: int, bidirectional: bool,
                 dense_units: int, dropout: float):
        super().__init__()
        self.bidirectional = bool(bidirectional)
        width = int(hidden_size) * (2 if self.bidirectional else 1)
        self.layers = nn.ModuleList([
            nn.LSTM(n_features if i == 0 else width, int(hidden_size), batch_first=True,
                    bidirectional=self.bidirectional) for i in range(int(n_layers))])
        self.between = nn.Dropout(float(dropout))
        self.head = nn.Sequential(nn.Dropout(float(dropout)), nn.Linear(width, int(dense_units)),
                                  nn.ReLU(), nn.Linear(int(dense_units), 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # x: (batch, window, features)
        h = None
        for i, layer in enumerate(self.layers):
            if i > 0:
                x = self.between(x)
            x, (h, _) = layer(x)
        # h: (directions, batch, hidden) of the last layer. The backward direction's final
        # state has read the whole window, unlike its output at the last time step.
        feat = torch.cat([h[0], h[1]], dim=1) if self.bidirectional else h[0]
        return self.head(feat).squeeze(-1)


def build_model(kind: str, params: dict, n_features: int, window: int) -> nn.Module:
    if kind == "cnn":
        return RULCNN(n_features, window, params["n_conv_layers"], params["n_filters"],
                      params["kernel_size"], params["dense_units"], params["dropout"])
    if kind == "lstm":
        return RULLSTM(n_features, params["n_layers"], params["hidden_size"], params["bidirectional"],
                       params["dense_units"], params["dropout"])
    raise ValueError(f"unknown network {kind!r}")


def set_dropout(model: nn.Module, active: bool) -> None:
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train(active)


def consistency_penalty(pred: torch.Tensor, pred_next: torch.Tensor, cap: float) -> torch.Tensor:
    """Degradation-consistency term for windows one cycle apart (predictions are RUL / cap).

    One cycle of operation removes at most one cycle of remaining life and never adds any,
    so the change of predicted RUL must lie in [-1, 0] cycles. Violations are squared, in
    the same units as the data loss; no labels are used."""
    d = (pred_next - pred) * cap
    return (torch.relu(d) ** 2 + torch.relu(-d - 1.0) ** 2).mean() / cap ** 2


@torch.no_grad()
def predict_nn(model: nn.Module, X: np.ndarray, cap: float, batch_size: int = 4096) -> np.ndarray:
    """Predicted RUL in cycles, clipped to [0, cap]. Non-finite outputs stay non-finite."""
    model.eval()
    dev = next(model.parameters()).device
    out = [model(torch.from_numpy(X[i:i + batch_size]).to(dev)).float().cpu().numpy()
           for i in range(0, len(X), batch_size)]
    return np.clip(np.concatenate(out) * cap, 0.0, cap)


def train_nn(kind: str, X_tr: np.ndarray, y_tr: np.ndarray, params: dict, *, cap: float,
             X_va: np.ndarray | None = None, y_va: np.ndarray | None = None,
             max_epochs: int = 100, patience: int = 10, epochs: int | None = None,
             grad_clip: float = 5.0, seed: int = 0, device: str | torch.device = "cpu",
             next_idx: np.ndarray | None = None, on_epoch=None):
    """Adam + MSE on RUL/cap, with gradient-norm clipping.

    With a validation set: early stopping on validation RMSE (cycles), best weights restored.
    Without one (final refit): exactly `epochs` epochs.
    params["consistency_weight"] > 0 adds the consistency term; `next_idx[p]` must then give
    the row of X_tr holding the same engine's next-cycle window (or -1)."""
    if X_va is None and epochs is None:
        raise ValueError("give a validation set or a fixed number of epochs")
    lam = float(params.get("consistency_weight", 0.0))
    if lam > 0 and next_idx is None:
        raise ValueError("consistency_weight > 0 needs next_idx")
    device = torch.device(device)
    configure_determinism()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = build_model(kind, params, X_tr.shape[2], X_tr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(params["learning_rate"]))
    Xt = torch.from_numpy(X_tr).to(device)
    yt = torch.from_numpy((y_tr / cap).astype(np.float32)).to(device)
    nxt = torch.from_numpy(np.asarray(next_idx, dtype=np.int64)).to(device) if lam > 0 else None
    n, bs = len(Xt), int(params["batch_size"])

    n_epochs = max_epochs if X_va is not None else int(epochs)
    best_val, best_epoch, best_state, history, diverged = math.inf, 0, None, [], False
    for epoch in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=gen).to(device)
        sq_sum = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(Xt[idx]), yt[idx])
            sq_sum += loss.item() * len(idx)
            if lam > 0:
                j = nxt[idx]
                keep = j >= 0
                m = int(keep.sum())
                if m:
                    set_dropout(model, False)       # both windows of a pair see the same network
                    out = model(torch.cat([Xt[idx[keep]], Xt[j[keep]]]))
                    set_dropout(model, True)
                    loss = loss + lam * consistency_penalty(out[:m], out[m:], cap)
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
            opt.step()
        train_rmse = math.sqrt(sq_sum / n) * cap if math.isfinite(sq_sum) else float("nan")
        val_rmse = None
        if X_va is not None:
            pred = predict_nn(model, X_va, cap)
            val_rmse = float(np.sqrt(np.mean((pred - y_va) ** 2)))
            if val_rmse < best_val - 1e-6:           # False for NaN
                best_val, best_epoch = val_rmse, epoch
                best_state = copy.deepcopy(model.state_dict())
        history.append((epoch, train_rmse, val_rmse))
        if on_epoch is not None:
            on_epoch(epoch, train_rmse, val_rmse)
        if not math.isfinite(train_rmse):
            diverged = True                          # weights are NaN: stop here
            break
        if X_va is not None and epoch - best_epoch >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    info = {"best_epoch": best_epoch if X_va is not None else len(history),
            "best_val_rmse": best_val if X_va is not None else None,
            "epochs_run": len(history), "diverged": diverged, "history": history}
    return model, info
