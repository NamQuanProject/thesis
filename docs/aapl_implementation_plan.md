# AAPL Implementation Plan (`AAPL-dev`)

Branch: `AAPL-dev`  
Date: 2026-12-25 (closed 2026-12-26)  
Status: **CLOSED AFTER PHASE 0 (hypothesis falsified; Phases 1–3 cancelled).** See full closure report and Phase 0 results in [aapl_branch_report.md](aapl_branch_report.md).  
Design spec: [aapl_design.md](aapl_design.md).

This plan turns [aapl_design.md](aapl_design.md) into a phased, low-risk engineering sequence that keeps the reference `base` (`HESTIA`) path completely untouched and verifies every mechanism with offline unit tests before spending GPU time.

---

## 1. File-by-File Change Map

### 1.1 New Modules (Minimal Coupling)

| File | Responsibility | Key classes / functions |
| --- | --- | --- |
| `lib/tangent_monitor.py` | Label-free tangent-breakdown measurement (`ε_t`), EMA smoothing, trust-ball norm check, cooldown, transient window `W`, and JSONL tracing | `compute_jvp_discrepancy(model, x, delta_ia3, eps=1e-6)`, `TangentMonitor` (`.observe(...)`, `.push_window(...)`, `.pop_window()`, `.clear_window()`, `.reset_after_spawn()`), `TraceWriter` (`aapl_trace.jsonl`) |
| `lib/lora_anchors.py` | In-place LoRA anchor weight management, `KeepLoRA`-style subspace tracking (`W_p` + `M_prev`), residual anchor spawning, and closest-pair SVD merging | `SubspaceBasis`, `LoRAAnchorManager` (`.snapshot_base(model)`, `.apply_anchor(model, lora_deltas)`, `.reset_to_base(model)`, `.spawn_anchor(...)`, `.merge_pair(...)`, `.param_count(...)`) |
| `lib/aapl.py` | Persistent anchor bank state (with CPU offload of inactive Gram accumulators), online training-time anchor routing, and main AAPL training loop | `AnchorState` (dataclass), `AnchorBank` (`.route(...)`, `.activate(...)`, `.deactivate(...)`, `.merge_closest(...)`), `learn_continually_aapl()` |
| `tests/test_aapl.py` | Fast, isolated, offline unit & integration tests (respecting `tests/conftest.py`'s socket block and `reset_config()`) | See Section 4 |

### 1.2 Minimal Edits to Existing Files

Per [docs/research_next.md](research_next.md), **do not add CLI variant flags until the corresponding phase's code exists**.

| File | Planned change | Why `base` stays safe |
| --- | --- | --- |
| `lib/config.py` | Add `root.aapl` edict (schema in Section 2.1) and validation checks in `validate_config()` | Default `aapl.enabled = False`, `aapl.trace_on_base = False`; all existing configs remain 100% valid |
| `main.py` | Dispatch to `learn_continually_aapl()` when `cfg.aapl.enabled`; in Phase 0, add optional read-only diagnostic hook when `cfg.aapl.trace_on_base` is `True` | `learn_continually()` control flow and RNG draws are untouched when both flags are `False` |
| `evaluate.py` | Support `evaluation_checkpoint.pth` `version: 3` and add `evaluate_aapl_bank(...)` supporting both `grouped` and `mixed` / `sample` protocols | Versions `1` and `2` keep their exact existing code paths |
| `scripts/run_imagenet_r.py` | *(Only after Phases 1–2 pass tests)* Add variants `aapl`, `aapl_single`, `aapl_no_orth`, `aapl_adapter_route` | Existing `base`, `class_gauss`, `coupled*`, `mass` variants unchanged |

---

## 2. Configuration & Artifact Schemas

### 2.1 Planned `root.aapl` Config Block (`lib/config.py`)

```python
root.aapl = edict()
root.aapl.enabled = False               # master switch; false preserves base path
root.aapl.trace_on_base = False         # Phase 0 read-only JVP discrepancy trace on base runs
root.aapl.max_anchors = 8               # M_max (1 reproduces single-anchor control)
root.aapl.lora_rank = 8                 # r_a for each frozen residual LoRA anchor
root.aapl.lora_blocks = [6, 7, 8, 9, 10, 11]
root.aapl.lora_targets = ['attn.qkv', 'mlp.fc1', 'mlp.fc2']
root.aapl.tangent_radius = 5.0          # trust-ball cap rho on ||delta_phi^(m)||_2
root.aapl.breakdown_tau = 0.15          # EMA threshold tau (re-calibrated from Phase 0 train traces)
root.aapl.ema_beta = 0.8                # EMA smoothing factor beta
root.aapl.window_size = 5               # transient window W (batches) for spawning; discarded after
root.aapl.spawn_cooldown = 30           # minimum batches between consecutive spawns
root.aapl.warm_steps = 15               # Adam steps to warm-fit B^(M) + new head on W
root.aapl.warm_lr = 1e-3                # learning rate for warm-fit
root.aapl.use_subspace_proj = True      # False = naive anchor ablation (aapl_no_orth)
root.aapl.svd_energy = 0.95             # energy threshold for W_p and M_prev bases
root.aapl.subspace_max_frac = 0.75      # cap protected basis dim so (M')^perp retains room
root.aapl.routing_mode = 'class_gauss'  # 'class_gauss' | 'anchor_gauss'
root.aapl.routing_space = 'pretrained'  # 'pretrained' (default, drift-free) | 'adapter' (ablation)
```

Validation rules in `validate_config()`:
- If `aapl.enabled` and `aapl.trace_on_base`, raise `ValueError` (mutually exclusive).
- Enforce `max_anchors >= 1`, `lora_rank >= 1`, `window_size >= 1`, `spawn_cooldown >= 0`, `warm_steps >= 1`, `0 <= ema_beta < 1`, `0 < svd_energy <= 1`, `0 < subspace_max_frac < 1`, `breakdown_tau > 0`, `tangent_radius > 0`.
- Enforce valid `lora_blocks` indices (`0..11` for ViT-B/16) and non-empty `lora_targets`.
- Require `improve.prediction == 'hard'` initially (specialist `mass` integration is a separate follow-up).

### 2.2 Telemetry Trace Schema (`aapl_trace.jsonl`)

Written one JSON object per line per streaming batch inside `cfg.dtask.output_dir` so Section 5.3 diagnostic plots (`ε̄_t` vs stream step `t`) can be generated directly without scraping logs:

```json
{
  "step": 42,
  "task_id": 2,
  "batch_idx": 10,
  "new_classes": [21, 24],
  "active_anchor": 1,
  "num_anchors": 2,
  "epsilon_t": 0.0834,
  "ema_epsilon_t": 0.0612,
  "delta_phi_norm": 1.421,
  "window_len": 0,
  "cooldown_left": 18,
  "decision": "update",
  "routing_loglik": -412.5,
  "batch_acc": 87.5,
  "unseen_label_flag": false
}
```

`decision` is one of `{"update", "buffer", "spawn", "merge_spawn"}` (or `"trace_only"` during Phase 0). `unseen_label_flag` is logged purely for post-hoc comparison against `base`'s unseen-label trigger—AAPL never branches on it.

### 2.3 Evaluation Checkpoint Schema (`evaluation_checkpoint.pth`, `version: 3`)

```python
{
    "version": 3,
    "adapters": [
        {
            "lora_deltas": {name: (A_cpu, B_cpu), ...},   # empty dict for anchor 0
            "ia3": {name: delta_cpu, ...},
            "head_weight": tensor_cpu,
            "head_bias": tensor_cpu,
            "sample_count": int,
            "seen_classes": list[int],
        },
        ...
    ],
    "key_bank": key_bank.state_dict() or None,
    "anchor_stats": anchor_gauss_stats_list,              # lightweight (n, sum, sum_sq) on CPU
    "class_mask": {m: sorted(seen_classes), ...},
    "seen_tasks": list[int],
    "acc_matrix": torch.from_numpy(acc_matrix),
    "stream": stream,
    "aapl_config": dict(cfg.aapl),
}
```

---

## 3. Phased Execution Roadmap & Exit Gates

### Phase 0 — Hypothesis Check: Tangent-Breakdown Signal (`ε_t`)
- **Status:** **Implemented on `AAPL-dev` (awaiting remote GPU server runs & pytest execution).** Files added/updated: `lib/tangent_monitor.py`, `lib/config.py`, `main.py` (`trace_on_base` read-only hook), `scripts/analyze_phase0_trace.py`, `tests/test_aapl.py`.
- **Goal:** Empirically test whether JVP relative discrepancy `ε_t` actually separates near-ImageNet (`Split CIFAR-100`) from distant-domain (`Split ImageNet-R` / `VTAB5T-large`) streams *before* building the full anchor bank.
- **Work:**
  1. Implement `lib/tangent_monitor.py` (`compute_jvp_discrepancy`, `TangentMonitor`, `TraceWriter`).
  2. Add `cfg.aapl.trace_on_base` read-only hook in `main.py` (uses `preserve_rng_state()` and leaves `backbone`, `vit_model`, and `net_g` unmodified).
  3. Add Phase 0 tests in `tests/test_aapl.py`:
     - Exact zero error (`ε_t < 1e-6`) on a linear dummy module.
     - Quadratic scaling (`ε_t(2·δ) / ε_t(δ) ≈ 4`) on a small nonlinear ViT-like block for small `δ`.
     - Verify `trace_on_base=True` produces identical updates/scores to `trace_on_base=False`.
  4. Run diagnostic traces on `Split CIFAR-100`, `Split ImageNet-R`, and `VTAB5T-large` (training stream only—no test-set tuning).
- **Exit gate:** Confirm `ε_t` behavior and pick initial training-side `(τ, ρ)` ranges. If `ε_t` is flat or purely noisy across distant domains, stop and re-evaluate the trigger design in [aapl_design.md](aapl_design.md) before writing Phase 1.

### Phase 1 — Core Hybrid AAPL (No Subspace Projection or Merging Yet)
- **Goal:** End-to-end runnable AAPL with `LoRA` anchors, `IA³` local tangent updates, non-polluting Case A/B branching, CPU-offloaded Gram accumulators, per-anchor heads, pretrained-space routing, and checkpoint re-evaluation.
- **Work:**
  1. Implement `lib/lora_anchors.py` (base weight snapshot, in-place `apply_anchor`/`reset_to_base`, basic warm-fit `spawn_anchor` with `use_subspace_proj=False`).
  2. Implement `lib/aapl.py` (`AnchorState`, `AnchorBank`, `learn_continually_aapl`).
  3. Implement `evaluation_checkpoint.pth` `version: 3` + `evaluate_aapl_bank()` in `evaluate.py` (grouped + mixed/per-sample evaluation).
  4. Wire `cfg.aapl.enabled` dispatch in `main.py` and `validate_config()` in `lib/config.py`.
  5. Expand `tests/test_aapl.py` (see Section 4).
- **Exit gate:** `pytest -q tests/` passes offline, plus a pilot run (`max_tasks=2, max_train_batches=2, max_eval_batches=2`) completes training **and** `evaluate.py --run-dir ...` matches `result.json` within `1e-5` on `avg_acc` and `forgetting`.

### Phase 2 — Residual Subspace Projection (`KeepLoRA`) & Budget-Cap Merging
- **Goal:** Add the orthogonality guarantee `A^(M) ⊥ [W_p, M_prev]` and bounded `M = M_max` merging.
- **Work:**
  1. Add `SubspaceBasis` (`W_p` truncated SVD, incremental QR/SVD `M_prev` update, rank-cap safety margin so residual space never collapses to `< 2 * r_a` dimensions).
  2. Enable `use_subspace_proj=True` path in `spawn_anchor`.
  3. Add closest-pair Gaussian distance + count-weighted SVD-refactored `merge_pair` in `LoRAAnchorManager` and `AnchorBank.merge_closest`.
  4. Add algebraic verification tests in `tests/test_aapl.py`: `||A^(M) @ M'_{M-1}||_F < 1e-5`, rank preservation after merge, and strict `len(anchors) <= max_anchors`.
- **Exit gate:** All unit/integration tests pass; run a short multi-domain pilot confirming spawns trigger orthogonally and merges keep `M <= M_max` without NaNs or VRAM growth.

### Phase 3 — Paired Benchmarks, Core Ablations & Thesis Artifacts
- **Goal:** Rigorous evaluation for thesis Sections 5.2–5.5.
- **Work:**
  1. Add AAPL variants (`aapl`, `aapl_single`, `aapl_no_orth`, `aapl_adapter_route`) to `scripts/run_imagenet_r.py` (and matching runner invocations for `Split CIFAR-100` and `VTAB5T-large`).
  2. Run paired seeds (`15, 30, 45`) comparing:
     - `base` (`HESTIA` fork)
     - `class_gauss` (pretrained-space routing control without multi-anchoring)
     - `aapl_single` (`max_anchors=1`, tests per-anchor head + routing isolation)
     - `aapl_no_orth` (`use_subspace_proj=False`, tests subspace projection contribution)
     - `aapl` (full method)
     - Optional: `aapl_adapter_route` (`routing_space='adapter'`, tests drift-free routing)
  3. Report **both** `routing_unit='batch'` (Tables 1–2 continuity) and `routing_unit='sample'` + `mixed_eval=True` (honest task-free evaluation) separately.
  4. Use existing `VTAB5T-large` subsets in `data/dataset.py` (`patch_camelyon` histopathology, `eurosat` & `resisc45` remote sensing) for the distant-domain / privacy-safe adaptation study with identical `ACC_κ` and `F_κ`.
  5. Generate thesis plots directly from `aapl_trace.jsonl`: `ε̄_t` vs stream step `t` (with vertical markers for spawns vs ground-truth shifts) and scatter of measured `ε_t` vs per-task forgetting `F_k`.
  6. Update `docs/run_records/` with exact commit hashes, commands, resource totals (wall time, peak GPU RAM, CPU RAM, LoRA/head bytes, anchor count), and negative or mixed findings.

---

## 4. Planned Test Suite (`tests/test_aapl.py`)

All tests must be small (tiny synthetic ViT / `pretrained=False`), deterministic, fast on CPU, and strictly offline (compatible with `tests/conftest.py`).

1. **`test_jvp_discrepancy_linear_exact`:** For a linear function of `δφ`, `compute_jvp_discrepancy` returns `< 1e-6`.
2. **`test_jvp_discrepancy_quadratic_scaling`:** On a tiny nonlinear ViT block, halving `δφ` reduces `ε_t` by ~`4×`.
3. **`test_anchor_weight_roundtrip_and_backbone_immutability`:** Applying `lora_deltas[m]` and calling `reset_to_base` recovers `W_0` exactly (`max abs diff == 0`), while the separate frozen `backbone` parameters are untouched.
4. **`test_subspace_orthogonality`:** With `use_subspace_proj=True`, newly spawned `A^(M)` satisfies `||A^(M) @ M'_{M-1}||_F < 1e-5` across all targeted projections, even after multiple sequential spawns.
5. **`test_merge_preserves_rank_and_cap`:** Reaching `M == M_max` triggers `merge_closest`, preserves `A.shape[0] == lora_rank`, keeps `len(anchors) <= M_max`, and merges `seen_classes` cleanly.
6. **`test_cpu_gpu_gram_offload_parity`:** Offloading inactive `(global_At_A, global_AtA_w)` to CPU and reloading reproduces the exact `_spd_solve` update.
7. **`test_non_polluting_breakdown_batch`:** When Case B triggers, the active anchor's `(global_At_A, global_AtA_w)` and `seen_classes` do not change on the breakdown batch.
8. **`test_trace_on_base_preserves_base_behavior`:** Enabling `trace_on_base=True` produces bit-identical IA³ updates and scores compared to `base` while emitting valid JSONL lines.
9. **`test_aapl_checkpoint_v3_roundtrip_eval`:** Saving `evaluation_checkpoint.pth` (`version: 3`) and re-evaluating via `evaluate.py`'s `run_evaluation()` yields exact agreement on `avg_acc` and `forgetting` for both `grouped` and `mixed` / `sample` protocols.
10. **`test_config_validation_rejects_invalid_aapl`:** Conflicting or out-of-range `cfg.aapl.*` values fail loudly in `validate_config()`.

---

## 5. Known Pitfalls & Guardrails

1. **`backbone` vs `net_g.model` separation:** In `main.py`, `net_g` currently wraps `backbone` directly. In `learn_continually_aapl()`, give `net_g` its own copy (or always restore `W_0` before routing) so LoRA offsets never contaminate `z_0 = backbone(x)['pre_logits']`.
2. **Do not pollute anchor `m*` on breakdown batches:** Always compute `(ε_t, ε̄_t, ||δφ||_2)` *before* calling `tangent_tuning_a_batch`. Case B pushes `B_t` to `W` and skips the Gram update.
3. **CPU-offload inactive `global_At_A`:** Each anchor's 12-block IA³ Gram matrices consume `~510 MB` in float32. Keeping only the active anchor on GPU avoids silent OOM at `M_max = 8`.
4. **Online routing bootstrap (`M = 1` & unseen classes):** Short-circuit to `m* = 0` when `M = 1`. Initialize every spawned anchor's density stats (`key_bank` + anchor-level Gaussian) immediately from `W` upon spawning so subsequent batches can route to it safely even before full classes are seen.
5. **RNG isolation & `mps` float64 safety:** Wrap auxiliary tracing and KMeans/SVD init in `preserve_rng_state()` so data-stream order stays identical across paired variants. When computing float64 covariance/Cholesky stats (as in `lib/task_keys.py` and `lib/train.py`), move tensors to CPU before casting to `float64` if running on Apple MPS.
6. **Clean local workspace note:** Check `main.py` / `lib/config.py` tests using `pytest -q tests/`. On macOS environments without an accepted Xcode license, avoid invoking `git` until the license is accepted; track branch state via `.git/HEAD` or run Git from a configured server/Linux environment.
