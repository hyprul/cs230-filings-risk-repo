"""PyTorch models: volatility MLP (core) and Sharpe-loss portfolio network (stretch)."""
import torch
import torch.nn as nn

from . import config as C

ACTS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


def init_weights(module, scheme=C.INIT):
    if isinstance(module, nn.Linear):
        if scheme == "xavier":
            nn.init.xavier_uniform_(module.weight)
        elif scheme == "kaiming":
            nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
        nn.init.zeros_(module.bias)


def mlp(d_in, hidden, d_out, dropout, activation):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), ACTS[activation](), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class VolMLP(nn.Module):
    """x -> predicted log realized volatility over the next quarter."""

    def __init__(self, d_in, hidden=C.HIDDEN, dropout=C.DROPOUT, activation=C.ACTIVATION):
        super().__init__()
        self.net = mlp(d_in, hidden, 1, dropout, activation)
        self.apply(init_weights)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class SharpeNet(nn.Module):
    """Scores each firm with a shared network; softmax over the firms in a quarter gives
    long-only portfolio weights. Works for any number of firms N."""

    def __init__(self, d_in, hidden=C.HIDDEN, dropout=C.DROPOUT, activation=C.ACTIVATION,
                 temperature=C.SHARPE_TEMP):
        super().__init__()
        self.scorer = mlp(d_in, hidden, 1, dropout, activation)
        self.temperature = temperature
        self.apply(init_weights)

    def forward(self, x_quarter):                       # (N, d)
        scores = self.scorer(x_quarter).squeeze(-1)     # (N,)
        return torch.softmax(scores / self.temperature, dim=0)


def sharpe_loss(w, daily_returns, w_ref=None, w_prev=None,
                beta=C.SHARPE_KL_BETA, lam=C.SHARPE_TURNOVER_LAMBDA, eps=1e-6):
    """Negative Sharpe of the portfolio's daily returns over the holding quarter, plus
    KL(w || w_ref) (stay near a sensible reference portfolio) and an L1 turnover penalty.

    w: (N,) weights; daily_returns: (D, N); w_ref, w_prev: (N,) or None."""
    R = daily_returns @ w                                # (D,) daily portfolio returns
    loss = -R.mean() / (R.std() + eps)
    if w_ref is not None and beta > 0:
        loss = loss + beta * (w * (torch.log(w + 1e-12) - torch.log(w_ref + 1e-12))).sum()
    if w_prev is not None and lam > 0:
        loss = loss + lam * (w - w_prev).abs().sum()
    return loss, R
