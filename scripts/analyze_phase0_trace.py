"""Analyze AAPL Phase 0 tangent-breakdown traces (`aapl_trace.jsonl`).

Compares near-ImageNet and distant-domain runs side by side to test whether
the JVP linearization discrepancy ``epsilon_feat`` (and ``pre_epsilon_feat``)
increases on distant domains and spikes at unannounced task switches.

Usage:
    python scripts/analyze_phase0_trace.py RUN_DIR [RUN_DIR ...] \
        [--boundary-batches 5] [--steady-start 10] \
        [--out phase0_summary.json] [--plot-dir phase0_plots]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


SUMMARY_METRICS = (
    "epsilon_feat",
    "epsilon_logit",
    "epsilon_prob",
    "pre_epsilon_feat",
    "delta_phi_norm",
    "delta_phi_rms",
    "nonlinearity_ratio",
    "mean_ood",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    if not records:
        raise ValueError(f"Trace file is empty: {path}")
    return records


def _quantiles(values: list[float]) -> dict[str, float | None]:
    clean = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not clean:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _load_per_task_forgetting(run_dir: Path, task_order: list[int]) -> dict[int, float]:
    mat_path = run_dir / "global_acc_matrix.pth"
    if not mat_path.exists():
        return {}
    try:
        import torch
    except Exception:
        return {}
    acc = torch.load(mat_path, map_location="cpu", weights_only=True)
    if not hasattr(acc, "numpy"):
        return {}
    mat = acc.numpy()
    if len(task_order) < 2:
        return {}
    last_step = len(task_order) - 1
    out: dict[int, float] = {}
    for tid in task_order[:-1]:
        if tid < mat.shape[0] and last_step < mat.shape[1]:
            out[int(tid)] = float(mat[tid, :last_step + 1].max() - mat[tid, last_step])
    return out


def _boundary_spike(
    records: list[dict[str, Any]],
    metric: str,
    boundary_batches: int,
    steady_start: int,
) -> dict[str, float | int | None]:
    boundary_vals = [
        float(r[metric])
        for r in records
        if r.get("task_step", 0) > 0
        and r.get("batch_in_task", 0) < boundary_batches
        and r.get(metric) is not None
        and np.isfinite(r[metric])
    ]
    steady_vals = [
        float(r[metric])
        for r in records
        if r.get("batch_in_task", 0) >= steady_start
        and r.get(metric) is not None
        and np.isfinite(r[metric])
    ]
    b_mean = float(np.mean(boundary_vals)) if boundary_vals else None
    s_mean = float(np.mean(steady_vals)) if steady_vals else None
    ratio = None if (b_mean is None or s_mean is None) else float(b_mean / (s_mean + 1e-12))
    return {
        "boundary_count": len(boundary_vals),
        "boundary_mean": b_mean,
        "steady_count": len(steady_vals),
        "steady_mean": s_mean,
        "spike_ratio": ratio,
    }


def _trigger_rate_grid(records: list[dict[str, Any]], metric: str = "epsilon_feat") -> list[dict[str, float]]:
    vals = np.asarray(
        [float(r[metric]) for r in records if r.get(metric) is not None and np.isfinite(r[metric])],
        dtype=np.float64,
    )
    if vals.size == 0:
        return []
    norms = np.asarray(
        [float(r["delta_phi_norm"]) for r in records if r.get("delta_phi_norm") is not None and np.isfinite(r["delta_phi_norm"])],
        dtype=np.float64,
    )
    tau_candidates = sorted({round(float(np.percentile(vals, q)), 6) for q in (75, 90, 95, 99)})
    out = []
    for tau in tau_candidates:
        out.append({
            "tau": tau,
            "frac_gt_tau": float((vals > tau).mean()),
            "p95_delta_phi_norm": float(np.percentile(norms, 95)) if norms.size else 0.0,
        })
    return out


def analyze_run(
    run_dir: str | Path,
    boundary_batches: int = 5,
    steady_start: int = 10,
) -> dict[str, Any]:
    """Compute Phase 0 tangent-breakdown summary statistics for one run directory."""
    run_path = Path(run_dir)
    trace_path = run_path / "aapl_trace.jsonl"
    if not trace_path.exists():
        raise FileNotFoundError(f"Missing {trace_path}")

    records = _load_jsonl(trace_path)
    config = json.loads((run_path / "config.json").read_text()) if (run_path / "config.json").exists() else {}
    result = json.loads((run_path / "result.json").read_text()) if (run_path / "result.json").exists() else {}

    task_order: list[int] = []
    for r in records:
        tid = int(r["task_id"])
        if tid not in task_order:
            task_order.append(tid)

    forgetting_by_task = _load_per_task_forgetting(run_path, task_order)

    metrics = {m: _quantiles([r.get(m) for r in records]) for m in SUMMARY_METRICS}
    spikes = {
        "pre_epsilon_feat": _boundary_spike(records, "pre_epsilon_feat", boundary_batches, steady_start),
        "epsilon_feat": _boundary_spike(records, "epsilon_feat", boundary_batches, steady_start),
    }

    by_task: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        by_task.setdefault(int(r["task_step"]), []).append(r)

    per_task = []
    corr_eps, corr_norm, corr_f = [], [], []
    for task_step in sorted(by_task):
        rows = by_task[task_step]
        tid = int(rows[0]["task_id"])
        eps_vals = [float(r["epsilon_feat"]) for r in rows if r.get("epsilon_feat") is not None]
        norm_vals = [float(r["delta_phi_norm"]) for r in rows if r.get("delta_phi_norm") is not None]
        mean_eps = float(np.mean(eps_vals)) if eps_vals else None
        p95_eps = float(np.percentile(eps_vals, 95)) if eps_vals else None
        mean_norm = float(np.mean(norm_vals)) if norm_vals else None
        max_norm = float(np.max(norm_vals)) if norm_vals else None
        forg = forgetting_by_task.get(tid)
        per_task.append({
            "task_step": task_step,
            "task_id": tid,
            "n_batches": len(rows),
            "mean_epsilon_feat": mean_eps,
            "p95_epsilon_feat": p95_eps,
            "mean_delta_phi_norm": mean_norm,
            "max_delta_phi_norm": max_norm,
            "splits_in_task": int(sum(1 for r in rows if r.get("base_triggered_split"))),
            "forgetting": forg,
        })
        if forg is not None and mean_eps is not None and max_norm is not None:
            corr_eps.append(mean_eps)
            corr_norm.append(max_norm)
            corr_f.append(forg)

    dataset = (config.get("dtask", {}) or {}).get("dataset") or config.get("run_label") or run_path.name
    return {
        "run_dir": str(run_path),
        "label": f"{dataset} ({run_path.name})",
        "dataset": dataset,
        "seed": config.get("seed", result.get("seed")),
        "n_batches": len(records),
        "n_tasks_seen": len(by_task),
        "base_splits": int(sum(1 for r in records if r.get("base_triggered_split"))),
        "avg_acc": result.get("avg_acc"),
        "forgetting": result.get("forgetting"),
        "metrics": metrics,
        "boundary_spikes": spikes,
        "per_task": per_task,
        "correlations": {
            "n_tasks": len(corr_f),
            "pearson_mean_epsilon_feat_vs_forgetting": _pearson(corr_eps, corr_f),
            "pearson_max_delta_phi_norm_vs_forgetting": _pearson(corr_norm, corr_f),
        },
        "tau_grid": _trigger_rate_grid(records, "epsilon_feat"),
    }


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "-"
    return f"{val:.{digits}f}"


def format_comparison_table(summaries: list[dict[str, Any]]) -> str:
    headers = [
        "Run",
        "Batches",
        "Splits",
        "Acc",
        "eps_feat mean",
        "eps_feat p95",
        "eps_feat max",
        "pre_eps spike",
        "||dphi|| p95",
        "r(eps,F)",
    ]
    rows = []
    for s in summaries:
        ef = s["metrics"]["epsilon_feat"]
        dn = s["metrics"]["delta_phi_norm"]
        sp = s["boundary_spikes"]["pre_epsilon_feat"]["spike_ratio"]
        corr = s["correlations"]["pearson_mean_epsilon_feat_vs_forgetting"]
        rows.append([
            s["label"],
            str(s["n_batches"]),
            str(s["base_splits"]),
            _fmt(s["avg_acc"], 2),
            _fmt(ef["mean"], 4),
            _fmt(ef["p95"], 4),
            _fmt(ef["max"], 4),
            _fmt(sp, 2),
            _fmt(dn["p95"], 3),
            _fmt(corr, 3),
        ])
    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    sep = " | "
    lines = [
        sep.join(h.ljust(widths[i]) for i, h in enumerate(headers)),
        "-+-".join("-" * w for w in widths),
    ]
    for r in rows:
        lines.append(sep.join(c.ljust(widths[i]) for i, c in enumerate(r)))
    return "\n".join(lines)


def _save_plots(summaries: list[dict[str, Any]], plot_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plots (matplotlib unavailable): {exc}")
        return

    plot_dir.mkdir(parents=True, exist_ok=True)
    eps_series = []
    labels = []
    for s in summaries:
        run_path = Path(s["run_dir"])
        records = _load_jsonl(run_path / "aapl_trace.jsonl")
        steps = [r["global_step"] for r in records]
        eps = [r["epsilon_feat"] for r in records]
        ema = [r["ema_epsilon_feat"] for r in records]
        pre_eps = [r["pre_epsilon_feat"] if r["pre_epsilon_feat"] is not None else np.nan for r in records]
        eps_series.append(eps)
        labels.append(s["label"])

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, eps, alpha=0.35, label="epsilon_feat (post-update)")
        ax.plot(steps, ema, linewidth=1.8, label="ema_epsilon_feat")
        ax.plot(steps, pre_eps, alpha=0.5, linestyle="--", linewidth=1.0, label="pre_epsilon_feat")

        prev_task = records[0]["task_step"]
        for r in records:
            if r["task_step"] != prev_task:
                ax.axvline(r["global_step"], color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
                prev_task = r["task_step"]
            if r.get("base_triggered_split"):
                ax.axvline(r["global_step"], color="crimson", linestyle=":", linewidth=1.0, alpha=0.8)

        ax.set_title(f"Phase 0 Tangent Discrepancy — {s['label']}")
        ax.set_xlabel("Stream step (batch)")
        ax.set_ylabel("Relative L2 JVP discrepancy")
        ax.legend(loc="upper right")
        fig.tight_layout()
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in run_path.name)
        fig.savefig(plot_dir / f"epsilon_trace_{safe}.png", dpi=150)
        plt.close(fig)

    if len(eps_series) >= 1:
        fig, ax = plt.subplots(figsize=(max(6, 2.5 * len(labels)), 4))
        ax.boxplot(eps_series, tick_labels=labels, showfliers=False)
        ax.set_title("Phase 0: epsilon_feat Distribution Across Runs")
        ax.set_ylabel("Relative L2 JVP discrepancy")
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        fig.savefig(plot_dir / "comparison_boxplot.png", dpi=150)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Run directories containing aapl_trace.jsonl")
    parser.add_argument("--boundary-batches", type=int, default=5, help="Initial batches per task treated as boundary")
    parser.add_argument("--steady-start", type=int, default=10, help="Batch index within task treated as steady state")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON summary output path")
    parser.add_argument("--plot-dir", type=Path, default=None, help="Optional directory to save diagnostic PNG plots")
    args = parser.parse_args()

    summaries = [analyze_run(d, args.boundary_batches, args.steady_start) for d in args.run_dirs]
    print(format_comparison_table(summaries))
    print("\nPhase 0 decision guide (see docs/aapl_design.md Section 5.3):")
    print("  - GO (Phase 1): distant domains show substantially higher epsilon_feat / pre_epsilon_feat")
    print("    than near-ImageNet (CIFAR-100), and pre_epsilon_feat spikes (>1.2x) at task switches.")
    print("  - RE-EVALUATE TRIGGER: epsilon_feat is flat across domains or uncorrelated with forgetting")
    print("    (consider epsilon_logit / epsilon_prob / nonlinearity_ratio or a different breakdown signal).")
    print("  - STOP: tiny epsilon_feat everywhere (single-anchor tangent regime already holds).")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nSaved summary JSON to {args.out}")

    if args.plot_dir is not None:
        _save_plots(summaries, args.plot_dir)
        print(f"Saved diagnostic plots to {args.plot_dir}")


if __name__ == "__main__":
    main()
