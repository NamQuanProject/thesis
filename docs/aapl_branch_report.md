# `AAPL-dev` Branch Report: Adaptive-Anchor Piecewise Linearization (Closed After Phase 0)

**Branch:** `AAPL-dev`  
**Evaluated commit:** `f963c45b1fabbd354344f68cfb36c7e0ca62b404` (`source_sha256`: `a81f8d4eecfd24125650f32626ff327f3a64f211d01b38be6c8a040b5ad0bd1e`)  
**Date:** 2026-12-26  
**Outcome:** **Closed after Phase 0 — Core Hypothesis Falsified.** Pivoting to Idea 2 (*Task-Free Spectral Single-LoRA Merging*, TF-SSM).

> **Executive Summary:** `AAPL-dev` proposed replacing `HESTIA`'s single global tangent plane around pretrained weights `θ_0` with an adaptively spawned bank of residual LoRA anchors triggered by forward-mode JVP linearization discrepancy (`ε_t`). Before investing weeks in building the full anchor bank, we ran a read-only **Phase 0 diagnostic** on unmodified `base` (`HESTIA`) across full 20-task `Split-CIFAR100` and `Imagenet-R` streams. The measurements cleanly **falsified** AAPL's premise: `epsilon_feat` was **3.2× higher** on near-ImageNet `Split-CIFAR100` (`86.73%` acc) than on distant-domain `Imagenet-R` (`58.67%` acc), ramped monotonically with batch count inside every segment rather than signaling domain shift, **dropped** (`0.78×–0.86×`) at exact task boundaries, and showed no meaningful partial correlation with forgetting. Instead, Phase 0 pinpointed the **actual** bottlenecks hurting `base` on `Imagenet-R`: **hard-masked test-time routing collapse** (`71.98%` batch / `40.41%` sample coverage) and **front-loaded forgetting from shared-head drift and growing 20-adapter competition**. Closing `AAPL-dev` early saved substantial engineering and GPU cost while yielding concrete diagnostic evidence directly reusable in the thesis.

---

## 1. What AAPL Is & What Was Proposed

### 1.1 Original Concept & Motivation
In the thesis draft ([KL_APCS23_Huy_Quan_01.pdf](../../../KL_APCS23_Huy_Quan_01.pdf), Tables 1–2), pretrained ViT+PEFT baselines perform strongly on near-ImageNet streams (`Split CIFAR-10/100`) but drop sharply on distant domains (`Split ImageNet-R`, `VTAB5T`). Building on `HESTIA` (Le et al., UAI 2026), **Adaptive-Anchor Piecewise Linearization (AAPL)** hypothesized that this gap stems from **single-anchor linearization bias**:

- First-order linearized adaptation around frozen pretrained weights `θ_0`,
  $$f_{\text{lin}}(x; \phi) = f(x; \theta_0) + J_{\theta_0}(x)\,\phi,$$
  yields commutative additive ridge statistics (`G = Σ J^T J + λI`, `b = Σ J^T y`), removing intra-distribution batch-order bias.
- By Taylor's theorem, the true network deviates from its tangent plane by a quadratic remainder `O(L_H ||φ||_2^2)`.
- AAPL hypothesized that near-ImageNet tasks (`CIFAR-100`) stay inside the linear regime (small `||φ*||_2`), whereas distant domains (`ImageNet-R`, `VTAB5T`) require large displacement `||φ*||_2`, causing linearization breakdown and forgetting.

Full concept note: [Idea1_Adaptive_Anchor_Piecewise_Linearization.md](../../../Idea1_Adaptive_Anchor_Piecewise_Linearization.md).  
Repository-aligned specification: [aapl_design.md](aapl_design.md).  
Phased engineering plan: [aapl_implementation_plan.md](aapl_implementation_plan.md).

### 1.2 Proposed Architecture for This Codebase
Rather than discarding this repository's optimized IA³ Woodbury solver and `per_sample` `torch.func` Jacobians (and accounting for the negative `coupled_sketch` result of `38.52%` vs `64.48%` at task 15 documented in [coupled_research.md](coupled_research.md)), AAPL was designed as a **two-level hybrid**:

1. **Coarse nonlinear anchors (`ΔW^(m)_anchor = B^(m) A^(m)`):** Frozen low-rank LoRA offsets (`r_a = 8`) on `blocks[6..11]` (`attn.qkv`, `mlp.fc1`, `mlp.fc2`), materialized in place onto base weights `W_0`.
2. **Fine local linearized adaptation (`δφ^(m)`):** HESTIA's existing blockwise IA³ solver (`l_k`, `l_v`, `l_ff`, 55,296 params across 12 blocks) linearized around `θ^(m)`, with inactive `~510 MB` `global_At_A` Gram matrices CPU-offloaded.
3. **Residual orthogonal spawning (`KeepLoRA`-style) & budget-cap merging:** Project new `A^(M)` into `(M'_{M-1})^\perp` where `M'_{M-1} = orth([W_p, M_prev])`, warm-fit `B^(M)` on a short transient window `W` (`w_size = 5` batches, discarded afterward), and merge closest anchors via truncated SVD if `M == M_max`.
4. **Drift-free pretrained-space routing & per-anchor heads:** Route via `ClassGaussianKeyBank` (`lib/task_keys.py`, `routing_space='pretrained'`) on strictly frozen `backbone` features `z_0 = g_{θ_0}(x)`, giving each anchor its own head `(head_weight, head_bias)`.
5. **Proposed task-free shift trigger (`ε_t`):** Exact forward-mode `torch.func.jvp` relative L2 discrepancy on `pre_logits`:
   $$\varepsilon_t = \frac{1}{b}\sum_{i=1}^b \frac{\|f_{\text{nl}}(x_i) - f_{\text{lin}}(x_i)\|_2}{\|f_{\text{nl}}(x_i)\|_2 + 10^{-6}},$$
   smoothed via EMA (`ε̄_t > τ`) alongside trust-ball norm (`||δφ^(m*)||_2 > ρ`).

### 1.3 Predeclared Phase 0 Exit / Falsification Criteria
From [aapl_design.md](aapl_design.md) Section 5.3, we committed to **stopping before Phase 1** if:
- `ε_t` failed to distinguish near-ImageNet (`Split-CIFAR100`) from distant-domain (`Imagenet-R`) streams;
- `ε_t` did not spike at unannounced task switches or merely tracked batch noise / norm growth; or
- `ε_t` had no meaningful relationship with forgetting after controlling for confounders.

---

## 2. What Was Implemented & Verified on `AAPL-dev`

> **Important protocol note:** **`aapl.enabled=true` was never implemented or trained.** Phase 0 intentionally ran **100% unmodified `base` (`HESTIA`)** with a read-only diagnostic hook (`aapl.trace_on_base=true`) to validate the core assumption first.

| File | Role on `AAPL-dev` |
| --- | --- |
| [aapl_design.md](aapl_design.md) | Complete hybrid architecture, memory ledger, theoretical scope boundaries, and falsification criteria |
| [aapl_implementation_plan.md](aapl_implementation_plan.md) | Phased engineering roadmap (Phases 0–3), config/artifact schemas, test list, and guardrails |
| [../lib/tangent_monitor.py](../lib/tangent_monitor.py) | `compute_jvp_discrepancy(...)` (forward-mode `torch.func.jvp` around `IA³ = 1`, zero model mutation, safe inside `no_grad`), `TangentMonitor` (EMA/cooldown/window), and `TraceWriter` (`allow_nan=False` JSONL) |
| [../lib/config.py](../lib/config.py) | Added `root.aapl` configuration block and strict `validate_config()` checks; explicitly rejects `aapl.enabled=true` as Phase 1 not implemented |
| [../main.py](../main.py) | Optional read-only `aapl.trace_on_base=true` hook inside `learn_continually()`, wrapped in `preserve_rng_state()`, writing per-batch `pre_*` and post-update discrepancy metrics to `aapl_trace.jsonl` |
| [../scripts/analyze_phase0_trace.py](../scripts/analyze_phase0_trace.py) | Pure-Python/NumPy trace analyzer computing quantiles, boundary-vs-steady spike ratios, forgetting correlations, and matplotlib trace/boxplot figures |
| [../tests/test_aapl.py](../tests/test_aapl.py) | 7 offline unit & integration tests (linear exactness, `4×` quadratic ViT scaling, `no_grad`/prefix parity, monitor/writer, config validation, exact `trace_on_base` parity with `base`, analyzer checks) |

**Preserved artifacts on disk:** All Phase 0 GPU outputs live under [../phase0_results/](../phase0_results/):
- [phase0_summary.json](../phase0_results/phase0_summary.json)
- [aapl-phase0-f963c45-20261226T064235Z-jacobian.json](../phase0_results/aapl-phase0-f963c45-20261226T064235Z-jacobian.json)
- [runs/cifar100_seed15/](../phase0_results/runs/cifar100_seed15/) (`aapl_trace.jsonl`, `config.json`, `progress.json`, `provenance.json`, `status.json`)
- [runs/imgn_r_seed15/](../phase0_results/runs/imgn_r_seed15/) (`aapl_trace.jsonl`, `config.json`, `progress.json`, `provenance.json`, `status.json`)
- [plots/epsilon_trace_cifar100_seed15.png](../phase0_results/plots/epsilon_trace_cifar100_seed15.png), [plots/epsilon_trace_imgn_r_seed15.png](../phase0_results/plots/epsilon_trace_imgn_r_seed15.png), [plots/comparison_boxplot.png](../phase0_results/plots/comparison_boxplot.png)

---

## 3. Phase 0 Experimental Setup & Provenance

- **Hardware / Software:** `NVIDIA RTX 6000 Ada Generation`, CUDA `12.6`, Linux `6.8.0-147-generic`, Python `3.12.16`, PyTorch `2.14.1+cu126`, `torchvision 0.29.1+cu126`, `timm 0.6.13`, `numpy 2.5.5`, `scikit-learn 1.10.0`, `scipy 1.18.1`.
- **Jacobian profile check** ([aapl-phase0-f963c45-20261226T064235Z-jacobian.json](../phase0_results/aapl-phase0-f963c45-20261226T064235Z-jacobian.json)): `per_sample` with `chunk=0` passed numerical equivalence against `batch` `chunk=1` (`max_abs_err = 6.08e-6`, `0.0571s` vs `0.3970s` median per training batch — ~`7.0×` faster; peak allocated `4.73 GB` vs `2.80 GB`).
- **Completed full 20-task runs** (`seed = 15`, `batch_size = 16`, `epochs = 25`, `vit_base_patch16_224`, `runtime.jacobian_mode = per_sample`, `runtime.jacobian_chunk_size = 0`, `runtime.efficient_head_loop = true`, `runtime.empty_cache_each_batch = false`, `aapl.trace_on_base = true`):
  - **`Split-CIFAR100`**: `50,000` training samples, `3,140` batches (`157` batches/task), `5,748.2s` elapsed.
  - **`Imagenet-R`**: `23,918` training samples, `1,503` batches (`58–98` batches/task), `3,290.6s` elapsed.

*(Note: `VTAB5T-large` was not included in this Phase 0 batch.)*

---

## 4. Phase 0 Empirical Results

### Table 1 — Overall Performance, Routing Coverage, and Tangent Discrepancy (`base` + read-only trace)

| Metric | `Split-CIFAR100` (near-ImageNet) | `Imagenet-R` (distant domain) | AAPL Hypothesis | Observed Reality |
| --- | ---: | ---: | --- | --- |
| Final `avg_acc` (%) | **86.73** | **58.67** | Distant domain fails from linearization bias | Distant domain fails despite being *more* linear |
| Final `forgetting` (pp) | 2.19 | 8.83 | Driven by `ε_t` | Driven by front-loaded early-task forgetting |
| `routing_batch` coverage | **90.63%** | **71.98%** | — | **28% of test batches hard-masked wrong on ImageNet-R** |
| `routing_sample` coverage | 55.96% | 40.41% | — | **60% of individual images hard-masked wrong on ImageNet-R** |
| `base_splits` | 19 | 19 | — | 19/19 triggered at `batch_in_task == 0` |
| `epsilon_feat` mean / p95 / max | **0.4615** / 0.9334 / 1.7430 | 0.1444 / 0.3331 / 1.1518 | Higher on ImageNet-R | **3.2× higher on CIFAR-100** |
| `epsilon_logit` mean / p95 | **0.3000** / 0.5865 | 0.1029 / 0.2320 | Higher on ImageNet-R | **2.9× higher on CIFAR-100** |
| `epsilon_prob` mean / p95 | **0.4045** / 1.0376 | 0.1864 / 0.5446 | Higher on ImageNet-R | **2.2× higher on CIFAR-100** |
| `pre_epsilon_feat` mean / p95 | **0.4396** / 0.8944 | 0.1129 / 0.2736 | Higher on ImageNet-R | **3.9× higher on CIFAR-100** |
| `nonlinearity_ratio` mean / p95 | **0.6884** / 0.9211 | 0.4628 / 0.7091 | Higher on ImageNet-R | **1.5× higher on CIFAR-100** |
| `\|\|δφ\|\|_2` mean / p95 / max | **4.061** / 6.999 / 7.685 | 2.608 / 4.903 / 5.598 | Larger on ImageNet-R | **1.6× larger on CIFAR-100** |

### Table 2 — Matched `segment_batch_idx` Progression (Controlling for Segment Length)

A natural objection is that `Split-CIFAR100` has twice as many batches per task (`157` vs `58–98`), letting `||δφ||` grow further. Controlling for exact batch index within each segment refutes that explanation:

| `seg_b` | CIFAR-100 `eps_feat` | CIFAR-100 `\|\|δφ\|\|` | CIFAR-100 `nl_ratio` | CIFAR-100 `nl_p` | ImageNet-R `eps_feat` | ImageNet-R `\|\|δφ\|\|` | ImageNet-R `nl_ratio` | ImageNet-R `nl_p` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.0035 | 0.033 | 0.0714 | 0.060 | 0.0027 | 0.076 | 0.0752 | 0.149 |
| 10 | 0.0855 | 0.572 | 0.3211 | 0.145 | 0.0482 | 0.891 | 0.3042 | 0.328 |
| 20 | 0.1591 | 1.176 | 0.4382 | 0.241 | 0.0651 | 1.572 | 0.3643 | 0.386 |
| 40 | 0.3235 | 2.561 | 0.6581 | 0.386 | 0.1870 | 2.843 | 0.5326 | 0.602 |
| 60 | **0.4569** | 3.608 | **0.7291** | 0.504 | 0.2448 | **3.989** | 0.5941 | **0.665** |
| 70 | **0.5149** | 4.110 | **0.7530** | 0.576 | 0.2498 | **4.462** | 0.6038 | **0.698** |
| 150 | 0.7196 | 6.826 | 0.8270 | 0.703 | — | — | — | — |

Even at equal segment age (`seg_b = 60, 70`), where `ImageNet-R` actually has slightly **larger** `||δφ||` (`3.99–4.46` vs `3.61–4.11`), `Split-CIFAR100` still exhibits **1.9×–2.1× higher** `epsilon_feat` and higher `nonlinearity_ratio`. Meanwhile, `ImageNet-R` fits its own training batches cleanly (`nl_p = 0.698`, `batch_acc = 100.00%` at `seg_b = 70`).

### Table 3 — Exact Task Boundary Behavior (`batch_in_task == 0`, Prior to `base` Reset, `n = 19` Transitions)

| Metric | `Split-CIFAR100` (`prev_end → b0`) | Ratio | `Imagenet-R` (`prev_end → b0`) | Ratio |
| --- | ---: | ---: | ---: | ---: |
| `pre_epsilon_feat` | `0.7177 → 0.5595` | **0.780× (drop)** | `0.1944 → 0.1670` | **0.859× (drop)** |
| `pre_epsilon_logit` | `0.4565 → 0.4012` | **0.879× (drop)** | `0.1365 → 0.1302` | **0.954× (drop)** |
| `pre_epsilon_prob` | `0.6225 → 0.0002` | **0.000× (drop)** | `0.1104 → 0.0001` | **0.001× (drop)** |
| `mean_ood` (GMM score) | `690.3 → 828.1` | 1.200× (rise) | `710.5 → 750.3` | 1.056× (rise) |

Instead of spiking at unannounced task transitions, `pre_epsilon_feat` **systematically drops** when a new task arrives. Intuitively, an adapter `δφ` fitted to task `k` produces stronger nonlinear feature interactions on task-`k` inputs than on unrelated task-`(k+1)` inputs—so JVP discrepancy is structurally unsuitable as an out-of-distribution / domain-shift detector.

### Table 4 — Per-Task Forgetting Correlation & Confounder Check (`n = 19` Tasks)

| Correlation | `Split-CIFAR100` | `Imagenet-R` |
| --- | ---: | ---: |
| Raw `r(mean_epsilon_feat, forgetting)` | `-0.142` | `+0.611` |
| Raw `r(max_delta_phi_norm, forgetting)` | `+0.246` | `+0.481` |
| `r(task_step, forgetting)` | `-0.041` | **`-0.701`** |
| `r(task_step, mean_epsilon_feat)` | `-0.664` | **`-0.601`** |
| `r(n_batches, mean_epsilon_feat)` | `NaN` (constant 157) | **`+0.725`** |
| **Partial `r(mean_epsilon_feat, forgetting \| task_step, n_batches)`** | **`-0.226`** | **`+0.155`** |

The apparent raw correlation on `Imagenet-R` (`+0.611`) is almost entirely confounded by `task_step` (early tasks suffer far more forgetting: `19.8%, 15.5%, 17.2%` on tasks 0–2 vs `0.0%` on tasks 15–18) and `n_batches`. Controlling for both collapses the partial correlation to `+0.155`.

### Side Finding — Extreme Router Sensitivity Across Jacobian Modes

Comparing this Phase 0 `base` run against the earlier 2026-11-15 `base` run recorded in [run_records/2026-11-15.md](run_records/2026-11-15.md) (same dataset, seed 15, split seed 0):

| `Imagenet-R` `base` Run | Jacobian Mode | `avg_acc` (%) | `forgetting` (pp) | `routing_batch` | `routing_sample` | Elapsed (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2026-11-15 (`8762601`) | `batch`, `chunk=1` | **63.06** | 5.31 | **78.92%** | 40.55% | 8,064.7 |
| 2026-12-26 (`f963c45`) | `per_sample`, `chunk=0` | **58.67** | 8.83 | **71.98%** | 40.41% | 3,290.6 |

Tiny float32 reduction-order differences (`max_abs_err = 6.08e-6` per batch) cascade through `KMeans` initialization and discrete accuracy tie-breaks (`select_metric='acc'`), shifting `routing_batch` by **`-6.94` percentage points** and final accuracy by **`-4.39` percentage points**, while `routing_sample` barely moves (`40.55%` vs `40.41%`). This independently confirms how fragile hard-masked adapter-space GMM routing is on `Imagenet-R`.

### Saved Diagnostic Plots
- [epsilon_trace_cifar100_seed15.png](../phase0_results/plots/epsilon_trace_cifar100_seed15.png) — clear sawtooth ramp from `~0.003` to `~0.72` inside every segment.
- [epsilon_trace_imgn_r_seed15.png](../phase0_results/plots/epsilon_trace_imgn_r_seed15.png) — same sawtooth shape, peaking much lower (`~0.25`).
- [comparison_boxplot.png](../phase0_results/plots/comparison_boxplot.png) — visualizes the inverted ordering (`CIFAR-100 >> ImageNet-R`).

---

## 5. Why We Decided to Close `AAPL-dev`

Mapping directly to our predeclared falsification criteria:

1. **Opposite domain ordering:** Near-ImageNet `Split-CIFAR100` (`86.73%` acc) operates far deeper outside the linear tangent regime (`epsilon_feat = 0.462`, `nl_ratio = 0.688`) than `Imagenet-R` (`58.67%` acc, `epsilon_feat = 0.144`, `nl_ratio = 0.463`), even when matched at identical `segment_batch_idx`.
2. **Invalid task-free trigger geometry:** `epsilon_feat` ramps monotonically with accumulated adapter norm `||δφ||` within every segment and **drops** (`0.78×–0.86×`) at exact task switches. Thresholding `ε̄_t > τ` would trigger mid-task on long easy tasks rather than at domain shifts.
3. **No independent link to forgetting:** Partial correlation between `epsilon_feat` and forgetting after controlling for `task_step` and `n_batches` is near zero (`-0.226` on CIFAR-100, `+0.155` on ImageNet-R).
4. **High implementation & compute cost for the wrong bottleneck:** Implementing Phase 1–2 (LoRA warm-fitting, `KeepLoRA` subspace bases, CPU-offloaded `510 MB/anchor` Gram matrices, `torch.func` Jacobians at `~1–2 hr/run`) would not fix hard-masked routing collapse (`28%` batch / `60%` sample errors) or shared-head drift.

**Scope caveats:**
- Both Phase 0 runs allowed `base`'s standard segment resets (`19/19` splits on batch 0) and did not run `VTAB5T-large`.
- Even if a no-reset or `VTAB5T-large` stream exhibited larger overall feature drift, the `0.78×–0.86×` boundary drop and within-segment norm ramp already rule out `ε_t` as a reliable task-free anchor-spawning trigger.

---

## 6. Reusable Material & Lessons for the Thesis

Even though `AAPL-dev` is closed without implementing Phase 1, its Phase 0 study provides high-value evidence for the thesis ([KL_APCS23_Huy_Quan_01.pdf](../../../KL_APCS23_Huy_Quan_01.pdf)):

1. **Empirical diagnosis for Section 1 / 3 / 5.3 ("What actually breaks `HESTIA` on distant domains?"):**
   - Directly rules out the tempting theoretical claim that single-anchor IA³ linearization error is the main bottleneck on `Imagenet-R`.
   - Quantifies that **`base` remains 100% accurate on training batches within each segment**, tolerates large nonlinearity (`eps_feat = 0.72`, `nl_ratio = 0.83`) on `CIFAR-100` at `86.73%` test accuracy, yet suffers **`72.0%–78.9%` batch / `40.4%–40.5%` sample routing coverage** and heavy early-task forgetting (`15%–20%` on tasks 0–2 vs `0%` on tasks 15–18) on `Imagenet-R`.
   - Highlights the `-4.39` pp accuracy swing (`63.06% → 58.67%`) caused purely by `-6.94` pp `routing_batch` drift between numerically equivalent Jacobian modes (`max_abs_err = 6.08e-6`).
2. **Direct motivation for pivoting to Idea 2 (TF-SSM):**
   - See [Idea2_Task_Free_Spectral_Single_LoRA_Merging.md](../../../Idea2_Task_Free_Spectral_Single_LoRA_Merging.md).
   - TF-SSM eliminates **both** real failure modes Phase 0 exposed: **zero test-time router** (one fixed-rank `O(1)` consolidated LoRA) and **drift-free additive cosine / Ridge-Gram prototype head**, using **input-space subspace novelty** `γ_t = ||(I - U_t U_t^T) X_t||_F^2 / ||X_t||_F^2` rather than adapter-space JVP error.
   - Standard PyTorch LoRA forward/backward passes plus closed-form `eigh`/`svd` merging only on trigger avoid expensive per-batch `torch.func` Jacobians.
3. **Reusable engineering & scientific workflow:**
   - Keep `lib/tangent_monitor.py` and `scripts/analyze_phase0_trace.py` as reproducible diagnostic tooling.
   - Apply the same **Phase 0 gate discipline** to TF-SSM before full multi-seed sweeps: first verify (i) `γ_t` spikes cleanly at task boundaries across `CIFAR-100`, `ImageNet-R`, and `VTAB5T-large`, and (ii) singular values of merged output drift `W* H^{1/2}` decay fast enough for fixed rank `r ∈ {16, 32}`.
4. **Suggested thesis phrasing (concise snippet):**
   > *"A diagnostic Phase 0 study measuring forward-mode JVP linearization discrepancy on unmodified HESTIA reveals that single-anchor nonlinearity does not explain distant-domain degradation: near-ImageNet Split-CIFAR100 (86.73% accuracy) exhibits 3.2× higher average discrepancy than Split ImageNet-R (58.67%), even at matched segment lengths, and discrepancy drops rather than spikes (0.78×–0.86×) at task switches. Instead, ImageNet-R failure tracks hard-masked routing collapse (71.98% batch / 40.41% sample coverage) and front-loaded forgetting (15.5%–19.8% on early tasks vs. 0% on late tasks), motivating a router-free, constant-memory consolidation framework with a drift-free prototype classifier."*
