"""Tangent-breakdown monitoring for Adaptive-Anchor Piecewise Linearization (AAPL).

Phase 0 provides a read-only diagnostic signal measuring how far the actual
nonlinear ViT diverges from its first-order IA3 tangent plane around the active
anchor:

    f_lin(x; delta) = f(x; theta, 1) + JVP_{IA3=1}(f(x; theta, .), delta)
    epsilon_feat    = mean_i ||f_nl(x_i) - f_lin(x_i)||_2 / (||f_nl(x_i)||_2 + eps)

The forward-mode JVP requires roughly one forward pass, never materializes full
Jacobians, and is label-free. ``TangentMonitor`` and ``TraceWriter`` are reused
unchanged in Phase 1.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.func import functional_call, jvp

from lib.experiment import plain
from lib.ia3 import is_ia3_param


def _to_cpu_double(tensor: torch.Tensor) -> torch.Tensor:
    """Move to CPU before casting to float64 (safe on Apple MPS)."""
    return tensor.detach().cpu().double()


def _resolve_delta(name: str, delta_ia3: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    if name in delta_ia3:
        return delta_ia3[name]
    prefixed = prefix + name
    if prefixed in delta_ia3:
        return delta_ia3[prefixed]
    raise KeyError(f"Missing IA3 delta for parameter {name!r} (also checked {prefixed!r})")


def compute_jvp_discrepancy(
    model: torch.nn.Module,
    x: torch.Tensor,
    delta_ia3: dict[str, torch.Tensor],
    target: torch.Tensor | None = None,
    prefix: str = "model.",
    eps: float = 1e-6,
) -> dict[str, float]:
    """Measure first-order IA3 linearization discrepancy via forward-mode JVP.

    Does not mutate ``model`` parameters or buffers, and does not build a
    reverse-mode autograd graph (all primals, tangents, and inputs are detached).
    Safe to call from inside a ``torch.no_grad()`` block.
    """
    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and positive")

    ia3_names: list[str] = []
    tangents_list: list[torch.Tensor] = []
    base_state: dict[str, torch.Tensor] = {}

    for name, param in model.named_parameters():
        detached = param.detach()
        base_state[name] = detached
        if is_ia3_param(name):
            ia3_names.append(name)
            raw_delta = _resolve_delta(name, delta_ia3, prefix)
            delta = raw_delta.detach().reshape(param.shape).to(device=param.device, dtype=param.dtype)
            tangents_list.append(delta)

    if not ia3_names:
        raise ValueError("Model contains no IA3 parameters (l_k, l_v, l_ff)")

    for name, buf in model.named_buffers():
        base_state[name] = buf.detach()

    primals = tuple(base_state[n] for n in ia3_names)
    tangents = tuple(tangents_list)
    x_det = x.detach()
    target_det = None if target is None else target.detach()

    def fn(*ia3_vals: torch.Tensor):
        state = dict(base_state)
        for name, val in zip(ia3_names, ia3_vals):
            state[name] = val
        out = functional_call(model, state, (x_det,))
        if isinstance(out, dict):
            pre_logits = out["pre_logits"]
            logits = out["logits"]
        else:
            pre_logits = out
            logits = out
        if target_det is not None:
            probs = logits.softmax(dim=1)
            tprob = torch.gather(probs, 1, target_det.to(logits.device).reshape(-1, 1)).squeeze(1)
            return pre_logits, logits, tprob
        return pre_logits, logits

    was_training = model.training
    if was_training:
        model.eval()
    try:
        with torch.enable_grad():
            primal_out, jvp_out = jvp(fn, primals, tangents)
        shifted_vals = tuple(p + t for p, t in zip(primals, tangents))
        with torch.no_grad():
            nl_out = fn(*shifted_vals)
    finally:
        if was_training:
            model.train()

    base_feat = _to_cpu_double(primal_out[0])
    jvp_feat = _to_cpu_double(jvp_out[0])
    nl_feat = _to_cpu_double(nl_out[0])

    base_logits = _to_cpu_double(primal_out[1])
    jvp_logits = _to_cpu_double(jvp_out[1])
    nl_logits = _to_cpu_double(nl_out[1])

    lin_feat = base_feat + jvp_feat
    lin_logits = base_logits + jvp_logits

    feat_err = (nl_feat - lin_feat).norm(dim=-1)
    feat_norm = nl_feat.norm(dim=-1)
    epsilon_feat = float((feat_err / (feat_norm + eps)).mean().item())
    epsilon_feat_abs = float(feat_err.mean().item())

    base_feat_norm = base_feat.norm(dim=-1)
    lin_feat_shift = float((jvp_feat.norm(dim=-1) / (base_feat_norm + eps)).mean().item())
    nonlinearity_ratio = float(epsilon_feat / (lin_feat_shift + 1e-8))

    logit_err = (nl_logits - lin_logits).norm(dim=-1)
    logit_norm = nl_logits.norm(dim=-1)
    epsilon_logit = float((logit_err / (logit_norm + eps)).mean().item())
    epsilon_logit_abs = float(logit_err.mean().item())

    block_norms = [float(_to_cpu_double(t).norm().item()) for t in tangents]
    total_numel = sum(t.numel() for t in tangents)
    delta_phi_norm = float(math.sqrt(sum(v * v for v in block_norms)))
    delta_phi_rms = float(delta_phi_norm / math.sqrt(max(total_numel, 1)))
    delta_phi_max_block_norm = float(max(block_norms))

    stats: dict[str, float] = {
        "epsilon_feat": epsilon_feat,
        "epsilon_feat_abs": epsilon_feat_abs,
        "lin_feat_shift": lin_feat_shift,
        "nonlinearity_ratio": nonlinearity_ratio,
        "epsilon_logit": epsilon_logit,
        "epsilon_logit_abs": epsilon_logit_abs,
        "delta_phi_norm": delta_phi_norm,
        "delta_phi_rms": delta_phi_rms,
        "delta_phi_max_block_norm": delta_phi_max_block_norm,
    }

    if target_det is not None:
        base_prob = _to_cpu_double(primal_out[2])
        jvp_prob = _to_cpu_double(jvp_out[2])
        nl_prob = _to_cpu_double(nl_out[2])
        lin_prob = base_prob + jvp_prob
        stats["epsilon_prob"] = float((nl_prob - lin_prob).abs().mean().item())
        stats["base_prob_mean"] = float(base_prob.mean().item())
        stats["nl_prob_mean"] = float(nl_prob.mean().item())

    for key, val in stats.items():
        if not math.isfinite(val):
            raise ValueError(f"Non-finite tangent discrepancy metric {key}={val}")

    return stats


class TangentMonitor:
    """EMA smoother, trust-ball check, cooldown tracker, and transient window."""

    def __init__(
        self,
        ema_beta: float = 0.8,
        breakdown_tau: float = 0.15,
        tangent_radius: float = 5.0,
        window_size: int = 5,
        spawn_cooldown: int = 30,
    ):
        if not math.isfinite(ema_beta) or not 0.0 <= ema_beta < 1.0:
            raise ValueError("ema_beta must be finite and in [0, 1)")
        if not math.isfinite(breakdown_tau) or breakdown_tau <= 0.0:
            raise ValueError("breakdown_tau must be finite and positive")
        if not math.isfinite(tangent_radius) or tangent_radius <= 0.0:
            raise ValueError("tangent_radius must be finite and positive")
        if type(window_size) is not int or window_size < 1:
            raise ValueError("window_size must be a positive integer")
        if type(spawn_cooldown) is not int or spawn_cooldown < 0:
            raise ValueError("spawn_cooldown must be a nonnegative integer")

        self.ema_beta = float(ema_beta)
        self.breakdown_tau = float(breakdown_tau)
        self.tangent_radius = float(tangent_radius)
        self.window_size = window_size
        self.spawn_cooldown = spawn_cooldown

        self.ema_epsilon: float | None = None
        self.cooldown_left: int = 0
        self.window: list[Any] = []
        self.steps: int = 0

    def observe(self, epsilon_t: float, delta_phi_norm: float) -> dict[str, Any]:
        """Update EMA with ``epsilon_t`` and report whether tangent breakdown triggered."""
        if not math.isfinite(epsilon_t) or not math.isfinite(delta_phi_norm):
            raise ValueError("epsilon_t and delta_phi_norm must be finite")
        eps_val = float(epsilon_t)
        norm_val = float(delta_phi_norm)
        if self.ema_epsilon is None:
            self.ema_epsilon = eps_val
        else:
            self.ema_epsilon = self.ema_beta * self.ema_epsilon + (1.0 - self.ema_beta) * eps_val
        self.steps += 1

        cooldown_before = self.cooldown_left
        would_break = (cooldown_before == 0) and (
            self.ema_epsilon > self.breakdown_tau or norm_val > self.tangent_radius
        )
        if self.cooldown_left > 0:
            self.cooldown_left -= 1

        return {
            "epsilon_t": eps_val,
            "ema_epsilon_t": float(self.ema_epsilon),
            "delta_phi_norm": norm_val,
            "cooldown_left": cooldown_before,
            "would_break": bool(would_break),
        }

    def push_window(self, item: Any) -> None:
        self.window.append(item)
        if len(self.window) > self.window_size:
            self.window = self.window[-self.window_size:]

    def window_ready(self) -> bool:
        return len(self.window) >= self.window_size

    def pop_window(self) -> list[Any]:
        items = self.window
        self.window = []
        return items

    def clear_window(self) -> None:
        self.window.clear()

    def reset_after_spawn(self) -> None:
        self.ema_epsilon = None
        self.window.clear()
        self.cooldown_left = self.spawn_cooldown


class TraceWriter:
    """Append-only JSONL writer for per-batch AAPL telemetry traces."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, record: dict[str, Any]) -> None:
        line = json.dumps(plain(record), sort_keys=True, allow_nan=False)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
