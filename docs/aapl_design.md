# Adaptive-Anchor Piecewise Linearization (AAPL): Design Specification

Branch: `AAPL-dev`  
Date: 2026-12-25 (closed 2026-12-26)  
Status: **CLOSED AFTER PHASE 0 (hypothesis falsified; not proceeding to Phase 1).** See full closure report and Phase 0 empirical evidence in [aapl_branch_report.md](aapl_branch_report.md). No Phase 1–3 AAPL training code was implemented.

Companion engineering plan: [aapl_implementation_plan.md](aapl_implementation_plan.md).  
Original concept note: [Idea1_Adaptive_Anchor_Piecewise_Linearization.md](../../../Idea1_Adaptive_Anchor_Piecewise_Linearization.md).

---

## 1. Context & Positioning in This Repository

This checkout implements a reproducible fork of `HESTIA` (`base`) plus several evaluated or prototyped research candidates:

| Variant | What it changes | Status recorded in repo docs |
| --- | --- | --- |
| `base` (`HESTIA` fork) | Blockwise IA³ tangent updates around frozen `θ_0`, GMM detection/routing, shared head | Reference run completed on ImageNet-R seed 15: `63.0568%` final (`64.4833%` at task 15) — see [docs/research_next.md](research_next.md) |
| `class_gauss` | Replaces adapter-space GMM routing with pretrained-space OAS-shrunk class-Gaussian keys (`lib/task_keys.py`) | Short pilot only (`4.6875%`); no completed full benchmark |
| `coupled` / `coupled_sketch` | Replaces blockwise IA³ solve with joint rank-128 sketched residual tangent fit (`lib/coupled_tangent.py`) | **Negative evidence:** `38.5186%` at task 15 vs `64.4833%` for `base`; interrupted at 18/20 — see [docs/coupled_research.md](coupled_research.md) |
| `mass` | Support-local specialist probability corrections with frozen per-adapter heads (`lib/mass_specialists.py`) | Short pilot only (`43.7500%`, equal to anchor alone) |

**Positioning of AAPL:** Rather than modifying HESTIA's local blockwise tangent solver or adding post-hoc probability ensembling alone, AAPL addresses the **single-anchor linearization assumption**: expanding around one global pretrained point `θ_0` incurs quadratic Taylor remainder error `O(L_H ||φ||_2^2)` when adapting to distant domains (e.g., `ImageNet-R`, `VTAB5T`). AAPL replaces the single global tangent plane with a small, bounded bank of `M <= M_max` local tangent anchors `θ^(m) = θ_0 + ΔW^(m)_anchor`, spawning a new residual anchor when an online tangent-breakdown monitor detects that the current tangent approximation has failed.

This specification keeps the reference `base` path immutable and preserves the repository's evaluation discipline:
- Grouped-batch (`routing_unit='batch'`) and per-sample / mixed-batch (`routing_unit='sample'`, `mixed_eval=True`) evaluation are reported separately and never pooled.
- Hyperparameters (`τ`, `ρ`, `r_a`, `M_max`) must be selected from training-side diagnostics, never final test scores.
- All comparisons use the same immutable data partitions, pretrained weights, class order, and paired seeds (`15, 30, 45`).

---

## 2. Repository Audit: Exact Gaps AAPL Addresses

| Mechanism | Current code in `coding_agent_code/thesis` | Consequence / gap for AAPL |
| --- | --- | --- |
| **Single expansion point** | `models/vision_transformer.py` defines ViT-B/16 with IA³ vectors (`l_k`: 768, `l_v`: 768, `l_ff`: 3072 across 12 blocks = **55,296** trainable parameters). `main.py` initializes `net_g = Net(backbone)` once at identity (`IA³ = 1`) and always calls `build_ia3_jacobian(net_g)` around `θ_0`. | Cannot move the expansion center for distant domains where the required displacement `||φ*||_2` leaves the tangent regime around `θ_0`. |
| **Label-dependent shift detection** | `main.py` (lines 204–214) runs `detect_convergence_stationary_streaming` on `online_gauss.score(...)` and then triggers a new segment only when `is_converged and not target_classes.issubset(within_seen_classes)`. | Cannot detect same-label domain shifts (covariate/style shifts without new labels), and splits near-ImageNet class streams purely because new labels appeared—even when `θ_0` suffices. |
| **One-way segment lifecycle** | `main.py` (lines 220–234) snapshots completed adapters, **zeros** `global_At_A` and `global_AtA_w`, resets IA³ to `1`, resets `online_gauss`, and creates a fresh Adam optimizer for the head. | Never routes training batches back to or resumes an existing anchor on recurring distributions; cannot maintain a bounded bank of `M <= M_max` active anchors. |
| **Shared mutable head (`base`)** | `base` mutates a single `vit_model.head` across tasks; later task updates alter earlier frozen adapters' predictions. (`mass` already mitigates this by saving per-adapter `head_weight` / `head_bias` in `snapshot_adapter`.) | Every AAPL anchor must own its own classification head `(head_weight, head_bias)` so later anchors do not overwrite earlier anchors' classifiers. |
| **Frozen-backbone aliasing** | `main.py` wraps `backbone` directly inside `net_g` and copies `vit_model.head` into both `backbone` and `net_g.model` every batch. | In AAPL, `backbone` must stay strictly frozen at `θ_0` (never mutated by LoRA offsets) so routing features `z_0 = g_{θ_0}(x)` stay drift-free across all anchors. |
| **Ready-to-reuse components** | `lib/task_keys.py` (`ClassGaussianKeyBank`, `routing_space='pretrained'`, OAS covariance shrinkage, additive stats); `lib/jacobians.py` (`batch` and `per_sample` `torch.func` Jacobians); `data/dataset.py` (`CIFAR10/100`, `Imagenet-R`, `VTAB5T`, and `VTAB5T-large` containing `patch_camelyon`, `eurosat`, `resisc45`). | Reuse directly instead of rewriting. |

**Key lesson from `coupled_research.md`:** Replacing HESTIA's blockwise IA³ ridge solver with a joint sketched residual fit degraded matched 15-task ImageNet-R accuracy from `64.4833%` to `38.5186%` (with the coupling, sketch, and target changes not yet isolated). Therefore, **AAPL keeps HESTIA's proven blockwise IA³ solver (`fast_solve=True`, Woodbury `m × m`) unchanged** inside each anchor's Case A update so the experiment cleanly isolates adaptive anchoring and tangent-breakdown triggering.

---

## 3. Architectural Choice: Hybrid LoRA Anchors + IA³ Local Tangent

A naive reading of the concept note might linearize directly with respect to LoRA weights `(A, B)`. In this codebase, that would blow up the Jacobian dimension and discard the optimized IA³ Woodbury solver and verified `per_sample` `vmap(grad)` path in `lib/jacobians.py` and `lib/train.py`.

AAPL therefore uses a **two-level hybrid parameterization**:

1. **Coarse nonlinear anchor (`ΔW^(m)_anchor = B^(m) A^(m)`):**
   - A frozen, low-rank **LoRA offset** (default rank `r_a = 8`) attached to selected late ViT linear projections (default `blocks[6..11]`, targets `attn.qkv`, `mlp.fc1`, `mlp.fc2`).
   - Materialized **in place** onto base weights: `W = W_0 + B^(m) @ A^(m)` (and restored cleanly to `W_0` when switching anchors or resetting).
   - **Benefits:**
     - Zero extra runtime modules inside `VisionTransformer` (`models/vision_transformer.py` stays unchanged!).
     - Preserves `inmemory_bank=True` (single `vit_model` + single `net_g.model` swapped in place).
     - Exposes genuine weight matrices and layer input activations for `KeepLoRA`-style orthogonal residual projection `A^(M) ⊥ M'_{M-1}`.
     - Optional ablation: **IA³-only nonlinear anchor** (`l_anchor` frozen + local `δφ`) to test whether multi-anchoring helps even without LoRA matrix capacity.

2. **Fine local linearized adaptation (`δφ^(m)`):**
   - Keeps the **exact existing IA³ parameterization** (`l_k`, `l_v`, `l_ff`, 55,296 parameters across all 12 blocks), initialized at identity `1` around `θ^(m)`.
   - `build_ia3_jacobian(net_g)` differentiates around `θ^(m)` (i.e., `net_g.model` with `ΔW^(m)_anchor` materialized and IA³ = `1`) using the exact existing `batch` or `per_sample` mode.
   - `tangent_tuning_a_batch` accumulates per-anchor additive statistics `(G^(m), b^(m))` and solves with `_spd_solve` / Woodbury `fast_solve=True`.

---

## 4. Core Mechanisms (Math Mapped to Codebase)

### 4.1 Anchor Bank State (`AnchorState`)

Maintain `M` anchors (`1 <= M <= M_max`), initialized at `M = 1` with anchor `0` at the pretrained weights `θ^(0) = θ_0` (`lora_deltas = {}`, `ΔW^(0) = 0`). Each anchor `m` stores:

- `lora_deltas`: `dict[str, tuple[Tensor, Tensor]]` — frozen `(A^(m), B^(m))` factors on target linear layers (empty dict for `m = 0`).
- `ia3_delta`: `dict[str, Tensor]` — local linearized displacement `δφ^(m)` around `θ^(m)`.
- `global_At_A`, `global_AtA_w`: per-anchor additive ridge accumulators for blockwise IA³ updates (`G^(m)`, `b^(m)`). **Inactive anchors keep these on CPU** (see Section 5).
- `head_weight`, `head_bias`, `head_opt_state`: per-anchor classification head and its Adam optimizer state so revisiting anchor `m` resumes cleanly without cross-anchor head forgetting.
- `seen_classes`: `set[int]` — classes routed to anchor `m` (used for class masking when `routing_unit` selects anchor `m` and for diagnostics).
- `sample_count`: `int` — number of samples assigned to anchor `m` (used for weighted merging at `M = M_max`).
- `density_stats`: frozen-backbone feature statistics `S^(m)` (wired into `ClassGaussianKeyBank` for class-conditional routing plus an anchor-level Gaussian `(n, sum, sum_sq)` for routing unseen-class batches online).

Also maintain one shared `SubspaceBasis` tracker across target layers:
- `W_p[layer]`: pretrained principal right-singular subspace of `W_0` (energy threshold `svd_energy`, default `0.95`, with a configurable rank cap so `(M'_{M-1})^\perp` stays non-empty).
- `M_prev[layer]`: orthonormal basis of dominant input activation directions collected from the transient windows of previously spawned anchors.

### 4.2 Exact, Fast Tangent-Breakdown Monitor (`ε_t`)

For an incoming mini-batch `B_t = (X_t, Y_t)` routed to anchor `m*`:

1. Do **not** estimate linearization error using `net_g`'s scalar target-class probability summed across 36 independent IA³ blocks—as shown in [docs/coupled_research.md](coupled_research.md), independent blockwise solves can systematically overestimate summed probability shifts.
2. Instead, compute a **single forward-mode `torch.func.jvp`** on the ViT's `pre_logits` around `θ^(m*)` (primal IA³ = `1`, tangent = `δφ^(m*)`):
   - `f_lin^(m*)(x; δφ) = f(x; θ^(m*), 1) + JVP_{IA³=1}(f(x; θ^(m*), ·), δφ)`.
   - `f_nl(x; δφ) = f(x; θ^(m*), 1 + δφ)`.
3. Compute the **scale-normalized L2 tangent discrepancy**:
   ```text
   ε_t = mean_{i=1..b} ( ||f_nl(x_i) - f_lin(x_i)||_2 / (||f_nl(x_i)||_2 + 1e-6) )
   ```
4. Properties:
   - **~1 forward-pass overhead** (no full Jacobian materialization).
   - **Label-free:** detects representation nonlinearity regardless of whether labels are new or repeated (fixing `base`'s unseen-label limitation).
   - **Scale-normalized:** makes a single threshold `τ` much more transferable across `CIFAR-100`, `ImageNet-R`, and `VTAB5T-large`.
   - **Exactness check:** for a linear function of `δφ`, `ε_t = 0`; on a smooth ViT, `ε_t` scales quadratically `O(||δφ||_2^2)` as `||δφ||_2 → 0`.
5. Track:
   - EMA smoothing: `ε̄_t = β ε̄_{t-1} + (1 - β) ε_t` (default `β = 0.8`).
   - Trust-ball norm check: `||δφ^(m*)||_2 <= ρ`.
   - Cooldown counter (`spawn_cooldown` batches after any spawn) to prevent thrashing.
   - Short FIFO transient window buffer `W` (default `w_size = 5` batches), **cleared immediately after spawning** (zero long-term raw-image replay).

### 4.3 Non-Polluting Case A / Case B Streaming Rule

On each mini-batch `B_t = (X_t, Y_t)` (no task IDs, no boundary signals):

1. Extract drift-free frozen features `Z_t = g_{θ_0}(X_t)` from the **unmodified `backbone`**.
2. Select nearest anchor `m*`:
   - If `M == 1`, `m* = 0`.
   - If `M > 1`, `m* = argmax_{m < M} score(mean(Z_t), S^(m))`.
3. Evaluate `ε_t` (with anchor `m*` materialized and current `δφ^(m*)`), update `ε̄_t`, and measure `||δφ^(m*)||_2`.
   - **Important non-pollution rule:** Perform this check **before** folding `B_t` into `(G^(m*), b^(m*))`. Breakdown batches go into `W`, not into anchor `m*`'s sufficient statistics.
4. **Case A — Inside Tangent Ball** (`cooldown > 0`, OR (`ε̄_t <= τ` and `||δφ^(m*)||_2 <= ρ`)):
   - Load anchor `m*`'s LoRA delta, head, optimizer state, and CPU-offloaded `(G^(m*), b^(m*))`.
   - Perform one head warm-start batch (`train_one_batch`, reusing `cache_features=imp.fast_head`).
   - Sync `vit_model.head` → `net_g.model.head` (keeping `net_g.model`'s IA³ at `1` and `ΔW^(m*)` loaded).
   - Call `tangent_tuning_a_batch(...)` with HESTIA's existing blockwise solver (`fast_solve=True`).
   - Apply updated `δφ^(m*)`, update `S^(m*)` and `key_bank` with frozen `Z_t`, save state back to `AnchorState(m*)`.
   - *(Note: if `W` had accumulated a few transient batches before `ε̄_t` dropped back below `τ`, flush/clear `W` cleanly without spawning.)*
5. **Case B — Tangent Breakdown** (`cooldown == 0` and (`ε̄_t > τ` or `||δφ^(m*)||_2 > ρ`)):
   - Push `B_t` into transient window `W` (do not update `G^(m*), b^(m*)`).
   - When `len(W) == w_size`:
     - If `M == M_max`, merge the closest pair of anchors first (Section 4.4).
     - Spawn residual anchor `θ^(M) = θ_0 + B^(M) A^(M)` from `W` (Section 4.4).
     - Initialize `(G^(M), b^(M)) = (0, 0)`, `δφ^(M) = 0`, fresh head initialized/warm-fitted on `W`, and `S^(M)` / `key_bank` entry from frozen features of `W`.
     - Clear `W`, reset `ε̄_t = 0`, set `cooldown = spawn_cooldown`, increment `M`.

*Optional ablation flag:* Compare triggering purely on `(ε̄_t, ||δφ||_2)` vs. also recording what `base`'s unseen-label trigger would have done in `aapl_trace.jsonl` (diagnostic only, never used to make AAPL decisions).

### 4.4 Orthogonal Residual Anchor Spawning (`KeepLoRA`-style) & Cap Merging

When spawning anchor `M` from transient window `W`:

1. Collect input activations `H_W` (shape `[N_tokens, d_in]`) for each target linear layer using temporary forward hooks on `vit_model` at `θ_0` (hooks removed immediately after).
2. If `use_subspace_proj=True`:
   - Form unified protected basis `M'_{M-1} = orth([W_p[layer], M_prev[layer]])` (rank capped to preserve residual dimensionality, e.g., at least `2 * r_a` free dims).
   - Project activations into the orthogonal complement: `H_perp = H_W - (H_W @ M'_{M-1}) @ M'_{M-1}.T`.
   - Set `A^(M)` (`[r_a, d_in]`) to the top-`r_a` right singular vectors of `H_perp` (guarantees `A^(M) @ M'_{M-1} ≈ 0`).
3. If `use_subspace_proj=False` (ablation):
   - Set `A^(M)` to the top-`r_a` right singular vectors of `H_W` (or Kaiming init).
4. Initialize `B^(M) = 0` (`[d_out, r_a]`), so at step 0 `ΔW^(M) = 0` (starts smoothly at `θ_0`).
5. Freeze `A^(M)` and all backbone weights; run a short Adam warm-fit (`warm_steps`, default `15`, `warm_lr = 1e-3`) on `W` optimizing only `{B^(M)}` and anchor `M`'s new head with standard CE loss (masked to classes observed in `W`).
6. Freeze `(A^(M), B^(M))`, discard `W`, and append top singular vectors of `H_W` (up to energy/rank cap) into `M_prev[layer]` via orthonormalized QR/SVD update.

**Cap fallback (`M == M_max`):**
- Compute pairwise frozen-feature Gaussian distance between existing anchors (symmetric KL or regularized Mahalanobis/cosine distance between anchor centroids).
- Merge the closest pair `(m1, m2)` with sample-count weights `w_1 = n_1/(n_1+n_2)`, `w_2 = 1 - w_1`:
  - Form merged matrix delta `ΔW_merge = w_1 B^(m1) A^(m1) + w_2 B^(m2) A^(m2)` and re-factor via truncated SVD to rank `r_a` (saving exact memory cap).
  - Merge `seen_classes`, `sample_count`, `density_stats`, and `key_bank` entries; merge `head_weight`/`head_bias` via count-weighted average (or re-warm-fit only on `W` if needed—keep simple average first).
  - Reset merged anchor's IA³ Gram accumulators `(G, b)` cleanly (or average only if anchor weights remain close; resetting avoids inconsistent Jacobians evaluated at two different anchors `θ^(m1) ≠ θ^(m2)`).
  - *Note:* Merging is strictly a budget-cap fallback; the `aapl_single` and `M_max` ablations measure how often it triggers.

### 4.5 Drift-Free Inference

Given test input `x` (no task ID):
1. Extract `z_0 = g_{θ_0}(x)` once using frozen `backbone` (zero router–expert co-drift).
2. Score anchors using `key_bank.log_likelihood_all(z_0)` (pretrained-space OAS-shrunk class-Gaussian mixture) or anchor-level Gaussian density (`routing_mode`).
3. Select `m(x)` per batch (`routing_unit='batch'`, for direct parity with `base` Tables 1–2) or per sample (`routing_unit='sample'`, honest task-free protocol; also evaluated with `mixed_eval=True`).
4. Materialize `(lora_deltas[m], ia3[m], head[m])` into the single `eval_model` and predict logits (masked to `class_mask[m]` in hard-routing mode, matching `evaluate.py`; unmasked or `mass`-completed variants can be studied separately as follow-ups).

---

## 5. Memory, Compute, and Theoretical Scope Ledger

### 5.1 Memory Footprint (ViT-B/16, `d=768`, `d_ff=3072`, `float32`)

| Component | Per anchor | For `M_max = 8` | Where stored |
| --- | --- | --- | --- |
| LoRA anchor factors (`r_a=8`, blocks `6..11`, `qkv` + `fc1` + `fc2`) | `~1.8 MB` | `~14.4 MB` | CPU (active on GPU) |
| IA³ vectors (`l_k, l_v, l_ff`, 12 blocks) | `~0.22 MB` | `~1.8 MB` | CPU/GPU |
| Classification head (`200 × 768 + 200`) | `~0.61 MB` | `~4.9 MB` | CPU (active on GPU) |
| IA³ Gram matrices `global_At_A` (12 blocks × `(768² + 768² + 3072²) × 4 B`) | **`~510 MB`** | **`~4.08 GB`** | **CPU RAM for inactive anchors; only active `m*` on GPU!** |
| Frozen `backbone` + `net_g.model` + `vit_model` | — | `3 × ~346 MB` (shared) | GPU (`~1.04 GB` total; `backbone` never mutated) |
| `SubspaceBasis` (`W_p` + `M_prev`, rank-capped) | — | `< 100 MB` | CPU |

**Critical engineering takeaway:** Never keep all `M_max` anchors' `global_At_A` matrices on GPU simultaneously, or an 8-anchor run silently wastes ~`4 GB` of VRAM. CPU-offloading inactive accumulators keeps GPU memory nearly flat with `M`.

### 5.2 Honest Theoretical Scope & Caveats

To stay aligned with the standards of [docs/research_next.md](research_next.md) and [docs/paper_story.md](paper_story.md):

1. **Intra-anchor order invariance:** Additive `(G^(m), b^(m))` yields exact permutation invariance *only for fixed Jacobians and fixed selected targets*. Because `main.py` updates each anchor's classification head with Adam every batch and copies it into `net_g.model`, full streaming AAPL is **not strictly order-invariant** (say so explicitly in the thesis!). The nonlinear discrepancy bound `G L_H ρ^2` bounds the gap between linearized and nonlinear losses around a fixed anchor `θ^(m)`.
2. **Distant-domain approximation bias:** Piecewise anchoring shrinks the Taylor remainder from `O(G L_H max_k ||φ_k*||_2^2)` to `O(G L_H max_k min_{m<M} ||φ_k* - ΔW^(m)_anchor||_2^2)` under local Lipschitz Jacobian assumptions—assuming the spawn mechanism actually places anchors near distant distributions.
3. **Cross-anchor interference:** When test inputs are hard-routed to a single anchor `m(x)`, anchor `m'` affects `D_m` only through: (a) router misclassification probability `η_R`, (b) optional soft-ensemble routing, and (c) anchor merging when `M = M_max`. Protecting `W_p` preserves general pretrained directions, and projecting `A^(m') ⊥ [W_p, M_prev]` bounds leakage in those shared/merged/misrouted cases by the SVD residual energy `δ_svd`. Make that exact link explicit when writing Appendix A.
4. **No replay claim:** `W` is a transient short window (`w_size ≈ 5` current batches) used only to fit a newly spawned anchor and discarded immediately—no past raw images are retained or replayed. Still, disclose `W` and its memory/compute cost explicitly in the resource ledger.
5. **No premature novelty/SOTA claims:** AAPL combines linearized adaptation (`HESTIA`), residual subspace LoRA (`KeepLoRA`), and frozen-feature density routing (`ClassGaussianKeyBank`). The thesis contribution hinges on empirical proof that tangent-breakdown triggering + residual anchoring outperforms fixed single-anchor baselines (`base`, `class_gauss`, `aapl_single`) on distant domains at matched budgets.

### 5.3 Predeclared Falsification / Rejection Criteria

Revise or reject the AAPL hypothesis if any of the following occurs:
- **Phase 0 failure:** Measured `ε_t` does not meaningfully distinguish near-ImageNet (`Split CIFAR-100`) from distant-domain (`Split ImageNet-R` / `VTAB5T-large`) streams, or only spikes due to batch noise / head updates.
- **No multi-anchor gain:** Multi-anchor `aapl` (`M_max = 8`) fails to outperform single-anchor `aapl_single` (`M_max = 1`) and `class_gauss` controls across paired seeds (`15, 30, 45`) on distant domains.
- **Routing-only gain:** Gains disappear when `base` is given the exact same pretrained-space `class_gauss` router and per-adapter frozen heads.
- **Subspace irrelevance:** `aapl` shows no retention/forgetting benefit over `aapl_no_orth` (`use_subspace_proj=False`) even under mixed/soft routing or capped merging.
- **Unreasonable overhead:** Anchor spawning or CPU/GPU swapping makes wall time or peak memory prohibitive relative to existing baselines.
