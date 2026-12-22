"""The graft adapter: reads Engram rows and writes into the recipient's final hidden state.

Injection point: after the recipient's output norm, i.e. the input of its LM head.

    value = W_value e                     donor projection of the fetched rows (5120)
    u     = value / rms(value)            as the donor's own final norm would see it
    v     = Qn (u - u_mean)               carried into the recipient's LM-head input space (6656)
    gate  = sigmoid(s * <P_h n(x), P_e n(e)> / sqrt(r) + b)   how well the look-up fits this context
                                          (n = divide by the root mean square)
    x'    = x + alpha * gate * v

W_value starts as the donor's own wkv value rows. Qn starts as the least-squares map that keeps
the donor's logits on the tokens both models share: head_recipient @ (Q u) ~ head_donor @ u.
alpha starts at 0, so an untrained adapter leaves the model unchanged.

u_mean is the average of u over the training text (zero unless asked for). Without it the adapter
can add the same vector at every position, which improves held-out loss a lot by fitting the kind
of text it was trained on and has nothing to do with what the rows say. With it, what the adapter
adds averages out to zero unless it depends on the rows.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def readout_map(recipient_head: np.ndarray, donor_head: np.ndarray, pairs: np.ndarray, ridge: float = 1e-2) -> np.ndarray:
    """Q [recipient_dim, donor_dim] minimizing |E_r Q - E_d|^2 over shared tokens (ridge-regularized)."""
    e_r = recipient_head[pairs[:, 0]].astype(np.float64)
    e_d = donor_head[pairs[:, 1]].astype(np.float64)
    gram = e_r.T @ e_r
    gram[np.diag_indices_from(gram)] += ridge * np.trace(gram) / len(gram)
    return np.linalg.solve(gram, e_r.T @ e_d).astype(np.float32)


RMS_EPS = 1e-6


def _rms_norm(t: torch.Tensor) -> torch.Tensor:
    return t * torch.rsqrt(t.square().mean(-1, keepdim=True) + RMS_EPS)


class TableModule(nn.Module):
    """Adapter for one donor table (24 rows of 256 values per position)."""

    def __init__(self, w_value: torch.Tensor, qn: torch.Tensor, rank: int, train_value: str):
        super().__init__()
        d_rec, d_in = qn.shape[0], w_value.shape[1]
        self.w_value = nn.Parameter(w_value.clone(), requires_grad=train_value == "all")
        self.qn = nn.Parameter(qn.clone(), requires_grad=train_value in ("q", "all"))
        self.p_h = nn.Parameter(torch.randn(rank, d_rec) / d_rec**0.5)
        self.p_e = nn.Parameter(torch.randn(rank, d_in) / d_in**0.5)
        self.s = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("u_mean", torch.zeros(w_value.shape[0]))
        self.rank = rank

    def unit_value(self, e: torch.Tensor) -> torch.Tensor:
        return _rms_norm(e @ self.w_value.T)

    def value(self, e: torch.Tensor) -> torch.Tensor:
        return (self.unit_value(e) - self.u_mean) @ self.qn.T

    def gate(self, x: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        dot = ((_rms_norm(x) @ self.p_h.T) * (_rms_norm(e) @ self.p_e.T)).sum(-1) / self.rank**0.5
        return torch.sigmoid(self.s * dot + self.b)

    def forward(self, x: torch.Tensor, e: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        return self.alpha * (self.gate(x, e) * keep).unsqueeze(-1) * self.value(e)


class GraftAdapter(nn.Module):
    def __init__(self, modules: dict[str, TableModule]):
        super().__init__()
        self.tables = nn.ModuleDict(modules)

    def forward(self, x: torch.Tensor, e: dict[str, torch.Tensor], keep: torch.Tensor) -> torch.Tensor:
        out = x
        for name, module in self.tables.items():
            out = out + module(x, e[name], keep)
        return out


class RecipientHead(nn.Module):
    """The recipient's LM head as llama.cpp computes it: cap * tanh(scale * W x / cap)."""

    def __init__(self, weight: torch.Tensor, scale: float, cap: float):
        super().__init__()
        self.register_buffer("weight", weight, persistent=False)
        self.scale, self.cap = scale, cap

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x.to(self.weight.dtype) @ self.weight.T).float() * self.scale
        return self.cap * torch.tanh(z / self.cap) if self.cap else z


def load_adapter(path: str) -> tuple[GraftAdapter, dict]:
    """Rebuild a GraftAdapter saved by tools/train_adapter.py. Returns it with the saved record."""
    saved = torch.load(path, map_location="cpu")
    state = saved["state"]
    modules = {
        str(layer): TableModule(state[f"tables.{layer}.w_value"], state[f"tables.{layer}.qn"], saved["rank"], "none")
        for layer in saved["layers"]
    }
    adapter = GraftAdapter(modules)
    missing = adapter.load_state_dict(state, strict=False)  # adapters saved before u_mean existed
    assert not missing.unexpected_keys and all(k.endswith("u_mean") for k in missing.missing_keys)
    return adapter, saved


def runtime_tensors(module: TableModule) -> dict[str, np.ndarray]:
    """One table's adapter as the llama.cpp runtime wants it: the scalars folded into the matrices.

        v    = readout.weight @ rms_norm(value.weight @ rows) + readout.bias
        gate = sigmoid(sum((gate_h.weight @ rms_norm(x)) * (gate_e.weight @ rms_norm(rows))) + gate_b.weight)
        x   += gate * v
    """
    get = lambda t: t.detach().float().cpu().numpy()
    alpha, s, b = float(module.alpha), float(module.s), float(module.b)
    qn, u_mean = get(module.qn), get(module.u_mean)
    out = {
        "value.weight": get(module.w_value),
        "readout.weight": alpha * qn,
        "gate_h.weight": get(module.p_h) * (s / module.rank**0.5),
        "gate_e.weight": get(module.p_e),
        "gate_b.weight": np.array([b], dtype=np.float32),
    }
    if np.any(u_mean):
        out["readout.bias"] = (-alpha * (qn @ u_mean)).astype(np.float32)
    return out
