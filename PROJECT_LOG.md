# RAFM Project Log

**Project**: Reasoning-Anchored Flow Matching for Continuous Latent Diffusion LMs
**Base Model**: Cola DLM (ByteDance Seed, 2026)
**Target**: ICLR 2027
**Started**: 2026-05-24

---

## Goal (Brief)

Inject CoT reasoning structure into Cola DLM's block-wise denoising trajectories
by adding anchor loss that constrains intermediate x-predictions to align with
reasoning step semantics. Target: >2 point GSM8K improvement over Endpoint Anchor
baseline, with interpretable intermediate block states.

Full proposal: `stage0/RAFM_proposal.md`

---

## High-Level Architecture

```
Text → VAE encode → latent z_0^(1:B)
                         ↓
  Block-causal DiT prior transport (Flow Matching)
                         ↓
         Anchor loss: ‖x̂₀^(b,t) - Enc(step_b)‖²
                         ↓
  VAE decode → answer tokens
```

---

## Current Phase: Stage 0 → Stage 1 Transition

Stage 0 diagnostic experiments are complete. Decision:
- **Anchor loss**: MSE on x̂₀ with Gaussian time kernel (σ=0.05, center t=0.5), λ=0.1
- **VAE role**: Content-level anchor (can distinguish steps, cannot detect correctness)
- **FM loss**: Provides correctness signal; anchor provides structure
- **Training**: bf16 DiT, VAE on CPU, autocast forward
- **Exp D passed**: gradients active, FM stable

Next: Scale to Stage 1 — full GSM8K training with 4-group comparison.

---

## Daily Log

### 2026-05-24

**Environment & Benchmark**
- [x] AutoDL cloud instance connected (RTX 4090 24GB, sshfs mounted)
- [x] Cola DLM model weights path fixed (double-nesting in hf_models)
- [x] 8 benchmark tasks re-run and verified (Task Avg 26.75% match)
- [x] RAFM proposal documented, stage0/ directory created

**Training Infrastructure & Experiment D**
- [x] rafm/ package created: data.py (GSM8K latent dataset), losses.py (FM + anchor), train.py (Exp D loop)
- [x] Infrastructure fixes: autocast dtype (match inference), DiT→bf16 + VAE→CPU (fit 24GB VRAM)
- [x] Exp D run: 48 samples, 200 steps, batch_size=2, lr=1e-4, λ=0.1
- [x] Exp D passed all criteria: FM stable (1.43→0.61), anchor gradients active (|g|=3.06 mean), anchor loss decreasing (0.035→0.018)
- [x] **Stage 0 COMPLETE**: all diagnostic experiments that can be done without full training are done

**Exp D Control (λ=0) Results (2026-05-24)**
- Pure FM control run: same 48 samples, 200 steps, λ=0
- Key finding: FM training alone reduces x̂₀-to-step distance by 58% (0.030→0.013)
  without any anchor loss — natural alignment occurs as FM quality improves
- λ=0.1 anchor loss decreased 47% (0.035→0.018) but did not clearly beat the control
- Implication: anchor signal may partially overlap with FM quality improvement;
  CoT SFT baseline (not just base model) is the real test in Stage 1
- The finding does NOT invalidate RAFM but raises the evidentiary bar for Stage 1

**Experiment C: VAE Reasoning Step Discrimination Probe**
- Detailed log: `stage0/exp_c_vae_probe/experiment_log.md`
- Iterated through 3 designs before getting it right:
  - v1: unfair comparison (cross-modal pos vs within-modal neg) → gap=-0.094 (misleading)
  - v2: conceptual error (step position is relational, not local) → gap=-0.022 (wrong test)
  - v3: 4 tests with proper design → conclusive results

Final results (v3, 200 GSM8K samples):

| Test | Metric | Value | Effect |
|---|---|---|---|
| 1. Cross-modal gap (fair) | pos - neg | **+0.125** | p<0.0001, d=0.69 |
| 2. Paraphrase gap | pos - neg | **+0.158** | p<0.0001, d=1.24 |
| 3. Logical error detection | correct - wrong | **+0.0003** | p=0.73, n.s. |
| 4. Operation classifier | CV acc (6-class) | **44.25%** | 2.65× chance |

Conclusions:
- VAE CAN match content across modalities (Test 1) and stay invariant to surface form (Test 2)
- VAE CANNOT detect logical correctness — correct and wrong formulas are equally close (Test 3)
- VAE retains structural info about operation types (Test 4)
- VAE as content-level anchor is viable (~λ=0.1); FM loss must provide correctness signal
- Earlier conclusion "VAE completely blind" was wrong — caused by unfair experimental design

**Experiment B: Attempted / Blocked**
- Cola DLM base model generates near-zero correct GSM8K answers (0/10 tested)
- The model was never trained on math reasoning — GSM8K is not in Cola DLM's benchmark suite
- Proposal placeholder "42.3%" has no source; actual base accuracy ≈ 0%
- Cannot perform correct-vs-incorrect comparison as designed
- Simplified version (x̂₀-to-step distance without correctness split) deferred to low priority

**Strategic Decisions (2026-05-24)**
- **All numbers in RAFM proposal are placeholders** — no results were pre-existing
- **Experiment B deprioritized**: the anchor loss form (MSE) was already decided by Exp C;
  the correct/incorrect split requires a model that can do the task at all
- **Priority shift to training infrastructure**: this is the critical path bottleneck.
  Cola DLM has no public training code; FM loss, anchor loss, optimizer, and loop
  must all be built from scratch
- **Exp A deferred**: requires training infrastructure + AR baseline that doesn't exist
- **Exp D becomes the next milestone**: minimal training loop (50 samples, 200 steps)
  to verify anchor loss gradients before scaling to Stage 1

**Next Actions**
- [x] Set up rafm/ training package (fork from cola_dlm source, import models)
- [x] Implement minimal FM training loop on GSM8K data
- [x] Add anchor loss (MSE, λ=0.1) with intermediate x-prediction capture
- [x] Run Exp D: 48 samples, 200 steps, verify gradients and FM loss stability
- [ ] (Background) Simplified Exp B if time permits

**Experiment D Results (2026-05-24)**
- Detailed log: `stage0/exp_d_gradient_test/experiment_log.md`
- All 3 criteria passed:
  - FM loss stable: 1.43 → 0.61 (< 2× threshold) ✅
  - Anchor gradient valid: max |g| = 52.57 (> 1e-6) ✅
  - Gradient flow sustained: mean |g| = 3.06 (> 1e-6) ✅
- Anchor loss decreased: 0.0346 → 0.0183 (model aligning to CoT anchors)
- Infrastructure fixes: dtype autocast (match inference pattern), DiT→bf16 + VAE→CPU (fit 24GB)
- **Stage 0 diagnostic phase is now COMPLETE** — all feasible experiments done
