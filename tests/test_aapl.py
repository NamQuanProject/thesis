"""Offline unit & integration tests for AAPL Phase 0 diagnostics.

Run with:  pytest -q tests/test_aapl.py
All tests use tiny synthetic modules/data and stay completely offline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.config import cfg, validate_config
from lib.tangent_monitor import TangentMonitor, TraceWriter, compute_jvp_discrepancy
from models.vision_transformer import VisionTransformer
from scripts.analyze_phase0_trace import analyze_run


class _LinearIA3Module(torch.nn.Module):
    def __init__(self, dim: int = 8):
        super().__init__()
        self.l_k = torch.nn.Parameter(torch.ones(dim))
        self.proj = torch.nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor):
        h = self.proj(x) * self.l_k
        return {"pre_logits": h, "logits": h}


def _tiny_vit(num_classes: int = 6) -> VisionTransformer:
    return VisionTransformer(
        img_size=32,
        patch_size=16,
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_classes=num_classes,
    )


def test_jvp_discrepancy_linear_exact():
    torch.manual_seed(0)
    model = _LinearIA3Module(dim=8).double().eval()
    x = torch.randn(4, 8, dtype=torch.double)
    delta = {"l_k": torch.randn(8, dtype=torch.double) * 0.5}
    stats = compute_jvp_discrepancy(model, x, delta)
    assert stats["epsilon_feat"] < 1e-12
    assert stats["epsilon_logit"] < 1e-12
    assert stats["epsilon_feat_abs"] < 1e-12


def test_jvp_discrepancy_quadratic_scaling_on_vit():
    torch.manual_seed(3)
    model = _tiny_vit(num_classes=6).double().eval()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    x = torch.randn(4, 3, 32, 32, dtype=torch.double)
    y = torch.tensor([0, 1, 2, 3])
    delta = {
        n: torch.randn_like(p) * 1e-2
        for n, p in model.named_parameters()
        if any(tag in n for tag in ("l_k", "l_v", "l_ff"))
    }
    half_delta = {n: 0.5 * v for n, v in delta.items()}

    s_full = compute_jvp_discrepancy(model, x, delta, target=y)
    s_half = compute_jvp_discrepancy(model, x, half_delta, target=y)

    for key in ("epsilon_feat", "epsilon_logit", "epsilon_prob"):
        ratio = s_full[key] / s_half[key]
        assert 3.5 < ratio < 4.5, (key, ratio, s_full[key], s_half[key])

    for n, p in model.named_parameters():
        torch.testing.assert_close(p, before[n], rtol=0, atol=0)


def test_jvp_discrepancy_inside_no_grad_and_prefix_handling():
    torch.manual_seed(5)
    model = _tiny_vit(num_classes=4).double().eval()
    x = torch.randn(3, 3, 32, 32, dtype=torch.double)
    y = torch.tensor([0, 2, 3])
    bare = {
        n: torch.randn_like(p) * 0.05
        for n, p in model.named_parameters()
        if any(tag in n for tag in ("l_k", "l_v", "l_ff"))
    }
    prefixed = {"model." + n: v for n, v in bare.items()}

    out_grad = compute_jvp_discrepancy(model, x, bare, target=y)
    with torch.no_grad():
        out_no_grad = compute_jvp_discrepancy(model, x, prefixed, target=y, prefix="model.")

    for key in out_grad:
        assert out_grad[key] == pytest.approx(out_no_grad[key], rel=1e-12, abs=1e-12)


def test_tangent_monitor_ema_cooldown_window_and_trace_writer(tmp_path):
    mon = TangentMonitor(ema_beta=0.5, breakdown_tau=0.2, tangent_radius=1.0, window_size=2, spawn_cooldown=2)

    o1 = mon.observe(0.1, 0.5)
    assert o1["ema_epsilon_t"] == pytest.approx(0.1)
    assert o1["would_break"] is False

    o2 = mon.observe(0.4, 0.5)  # ema = 0.25 > 0.2
    assert o2["ema_epsilon_t"] == pytest.approx(0.25)
    assert o2["would_break"] is True

    o3 = mon.observe(0.05, 1.5)  # norm > 1.0
    assert o3["would_break"] is True

    mon.push_window("b1")
    assert not mon.window_ready()
    mon.push_window("b2")
    assert mon.window_ready()
    mon.push_window("b3")
    assert mon.pop_window() == ["b2", "b3"]

    mon.reset_after_spawn()
    assert mon.ema_epsilon is None
    assert mon.cooldown_left == 2
    o4 = mon.observe(0.9, 9.0)
    assert o4["would_break"] is False and o4["cooldown_left"] == 2
    o5 = mon.observe(0.9, 9.0)
    assert o5["would_break"] is False and o5["cooldown_left"] == 1
    o6 = mon.observe(0.9, 9.0)
    assert o6["would_break"] is True and o6["cooldown_left"] == 0

    trace_path = tmp_path / "trace.jsonl"
    with TraceWriter(trace_path) as writer:
        writer.write({"step": 0, "epsilon_feat": 0.123})
        with pytest.raises(ValueError):
            writer.write({"step": 1, "epsilon_feat": float("nan")})
    lines = [json.loads(line) for line in trace_path.read_text().splitlines()]
    assert lines == [{"epsilon_feat": 0.123, "step": 0}]


def test_config_validation_aapl_phase0():
    assert cfg.aapl.enabled is False
    assert cfg.aapl.trace_on_base is False
    validate_config()

    cfg.aapl.trace_on_base = True
    validate_config()

    cfg.aapl.enabled = True
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_config()

    cfg.aapl.trace_on_base = False
    with pytest.raises(ValueError, match="Phase 1"):
        validate_config()

    cfg.aapl.enabled = False
    cfg.aapl.ema_beta = 1.0
    with pytest.raises(ValueError, match="ema_beta"):
        validate_config()

    cfg.aapl.ema_beta = 0.8
    cfg.aapl.lora_blocks = [12]
    with pytest.raises(ValueError, match="lora_blocks"):
        validate_config()

    cfg.aapl.lora_blocks = [6, 7]
    cfg.aapl.breakdown_tau = 0.0
    with pytest.raises(ValueError, match="breakdown_tau"):
        validate_config()


def test_trace_on_base_preserves_base_behavior(tmp_path, monkeypatch):
    import main as train_main

    torch.manual_seed(11)
    task_data = []
    for tid in range(2):
        x = torch.randn(8, 3, 32, 32)
        y = torch.tensor([tid * 2, tid * 2 + 1] * 4, dtype=torch.long)
        ds = TensorDataset(x, y)
        task_data.append({
            "train": DataLoader(ds, batch_size=4, shuffle=False),
            "val": DataLoader(ds, batch_size=4, shuffle=False),
        })
    masks = [[0, 1], [2, 3]]
    base_vit = _tiny_vit(num_classes=4)

    def _fake_create_model(*args, **kwargs):
        import copy
        return copy.deepcopy(base_vit)

    monkeypatch.setattr(train_main, "create_model", _fake_create_model)
    monkeypatch.setattr(train_main, "build_continual_dataloader", lambda batch_size: (task_data, masks))

    results = []
    ckpts = []
    for trace_flag, name in ((False, "plain"), (True, "traced")):
        out_dir = tmp_path / name
        out_dir.mkdir()
        cfg.seed = 15
        cfg.device = torch.device("cpu")
        cfg.dtask.nb_classes = 4
        cfg.dtask.batch_size = 4
        cfg.dtask.epochs = 1
        cfg.dtask.pretrained = False
        cfg.dtask.drop = 0.0
        cfg.dtask.drop_path = 0.0
        cfg.dtask.output_dir = str(out_dir)
        cfg.continual.n_tasks = 2
        cfg.continual.shuffle_task = False
        cfg.signature.n_clusters = 2
        cfg.signature.cooldown_limit = 10
        cfg.improve.refine_max_iters = 2
        cfg.improve.fast_head = True
        cfg.improve.fast_solve = True
        cfg.runtime.max_tasks = 2
        cfg.runtime.max_train_batches = 2
        cfg.runtime.max_eval_batches = 2
        cfg.runtime.empty_cache_each_batch = False
        cfg.aapl.enabled = False
        cfg.aapl.trace_on_base = trace_flag

        train_main.set_seed(cfg.seed)
        results.append(train_main.learn_continually())
        ckpts.append(torch.load(out_dir / "evaluation_checkpoint.pth", map_location="cpu", weights_only=False))

    assert results[0]["avg_acc"] == pytest.approx(results[1]["avg_acc"], abs=1e-7)
    torch.testing.assert_close(
        torch.from_numpy(results[0]["acc_matrix"]),
        torch.from_numpy(results[1]["acc_matrix"]),
        atol=1e-7,
        rtol=0,
    )
    for k in ckpts[0]["adapters"][0]["ia3"]:
        torch.testing.assert_close(
            ckpts[0]["adapters"][0]["ia3"][k],
            ckpts[1]["adapters"][0]["ia3"][k],
            atol=1e-7,
            rtol=0,
        )

    assert not (tmp_path / "plain" / "aapl_trace.jsonl").exists()
    trace_lines = [json.loads(line) for line in (tmp_path / "traced" / "aapl_trace.jsonl").read_text().splitlines()]
    assert len(trace_lines) == 4
    assert trace_lines[0]["pre_epsilon_feat"] is None
    for row in trace_lines[1:]:
        assert row["pre_epsilon_feat"] is not None and row["pre_epsilon_feat"] >= 0.0
    for row in trace_lines:
        assert row["decision"] == "trace_only"
        assert row["epsilon_feat"] >= 0.0


def test_analyze_phase0_trace_computes_quantiles_and_boundary_spike(tmp_path):
    run_dir = tmp_path / "sample_run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps({"dtask": {"dataset": "VTAB5T-large"}, "seed": 25}))
    (run_dir / "result.json").write_text(json.dumps({"avg_acc": 72.5, "forgetting": 5.1, "seed": 25}))

    records = []
    step = 0
    for task_step in range(2):
        for batch_in_task in range(15):
            is_boundary = task_step > 0 and batch_in_task < 3
            records.append({
                "global_step": step,
                "task_step": task_step,
                "task_id": task_step,
                "batch_in_task": batch_in_task,
                "epsilon_feat": 0.20 if is_boundary else 0.05,
                "epsilon_logit": 0.25 if is_boundary else 0.06,
                "epsilon_prob": 0.10 if is_boundary else 0.02,
                "pre_epsilon_feat": None if step == 0 else (0.30 if is_boundary else 0.05),
                "delta_phi_norm": 1.0 + 0.05 * batch_in_task,
                "delta_phi_rms": 0.01,
                "nonlinearity_ratio": 0.3 if is_boundary else 0.08,
                "mean_ood": 10.0,
                "ema_epsilon_feat": 0.1,
                "base_triggered_split": task_step == 1 and batch_in_task == 0,
            })
            step += 1

    with (run_dir / "aapl_trace.jsonl").open("w") as handle:
        for r in records:
            handle.write(json.dumps(r) + "\n")

    summary = analyze_run(run_dir, boundary_batches=3, steady_start=10)
    assert summary["n_batches"] == 30
    assert summary["base_splits"] == 1
    assert summary["boundary_spikes"]["pre_epsilon_feat"]["spike_ratio"] == pytest.approx(6.0, rel=1e-6)
    assert summary["boundary_spikes"]["epsilon_feat"]["spike_ratio"] == pytest.approx(4.0, rel=1e-6)
    assert summary["metrics"]["epsilon_feat"]["max"] == pytest.approx(0.20)
