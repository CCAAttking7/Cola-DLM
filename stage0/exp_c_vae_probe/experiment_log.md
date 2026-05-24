# Experiment C: Reasoning Step Discrimination Probe

**Date**: 2026-05-24
**Status**: Complete (final design: 4 tests)

## Objective

Test whether Cola DLM's frozen VAE latent space (d=16) can distinguish different
mathematical reasoning steps. This is the prerequisite for using VAE latents as
anchor targets in RAFM.

## Method (corrected v3)

200 GSM8K training samples, 704 reasoning steps, each step parsed as NL text + formula.
VAE encode → mean pool → (16,) vector. Four independent tests:

| Test | Positive pair | Negative pair | What it measures |
|---|---|---|---|
| 1 | NL(step_i) ↔ Formula(step_i) | NL(step_i) ↔ Formula(step_j), j≠i | Content-specific cross-modal alignment |
| 2 | NL_original ↔ NL_rephrased (template) | NL_original ↔ NL(step_j), j≠i | Surface-form invariance |
| 3 | NL(step_i) ↔ CorrectFormula(step_i) | NL(step_i) ↔ WrongFormula(step_i) | Logical correctness sensitivity |
| 4 | Linear classifier on VAE encoding → operation type (add/sub/mul/div/mixed) | (chance = 1/6) | Structural information retention |

Test 3 uses paired t-test (same step, correct vs wrong formula). All other tests
use independent t-test with Cohen's d.

### Previous failed attempts (v1, v2)

- **v1**: pos = NL↔Formula, neg = NL↔NL. Unfair comparison (cross-modal vs within-modal). gap = -0.094.
- **v2**: pos = same-step-index across problems. Conceptual error: step position is a relational property, not extractable from single-step text. gap = -0.022.

## Results

### Test 1: Fair Cross-Modal Gap

| Metric | Value |
|---|---|
| Pos mean (NL↔Formula, same step) | 0.5835 |
| Neg mean (NL↔Formula, diff step) | 0.4582 |
| **Gap** | **+0.1254** ✅ |
| Welch t-test | t=12.55, p<0.0001 |
| Cohen's d | 0.686 |

NL-to-formula mapping is **content-specific**: VAE places the NL and formula
of the same step closer than NL and formula of different steps. Medium-large effect.

### Test 2: Paraphrase Gap (template-based)

| Metric | Value |
|---|---|
| Pos mean (original↔rephrased) | 0.8929 |
| Neg mean (original↔other step) | 0.7352 |
| **Gap** | **+0.1577** ✅ |
| Welch t-test | t=18.55, p<0.0001 |
| Cohen's d | 1.242 |

VAE encoding is **stable under surface form variation**. Template-based
paraphrases (word substitutions) are much closer to the original than
different steps are. Very large effect.

### Test 3: Logical Error Detection

| Metric | Value |
|---|---|
| Correct (NL↔CorrectFormula) | 0.5856 |
| Wrong (NL↔WrongFormula) | 0.5853 |
| **Gap** | **+0.0003** ❌ |
| Paired t-test | t=0.34, p=0.73 |
| Cohen's d | 0.002 |

VAE **cannot distinguish correct from logically altered formulas**.
The encoding distance to a correct formula vs a wrong formula is nearly
identical. This is a genuine limitation: VAE captures text content but
not mathematical correctness.

### Test 4: Operation-Type Classifier

| Metric | Value |
|---|---|
| Classes | 6 (addition, subtraction, multiplication, division, mixed, unknown) |
| Chance | 16.7% |
| **5-fold CV accuracy** | **44.25%** ✅ |
| Ratio vs chance | 2.65× |

VAE encoding preserves **structural information** about what arithmetic
operation a step performs, at 2.65× above chance. This is a sanity check
that VAE hasn't completely collapsed reasoning-relevant features.

### External Encoder Comparison (MiniLM 384d)

| Metric | VAE (16d) | MiniLM (384d) |
|---|---|---|
| Classifier CV acc | **23.87%** | 18.32% |
| Classifier train acc | 34.09% | 98.01% |

MiniLM performs **worse** than VAE despite 24× more dimensions. Its high
dimensionality causes severe overfitting without improving generalization.
External sentence encoder is not a straightforward upgrade.

## Interpretation

VAE latent space (d=16) has **partial but meaningful** semantic discrimination:

1. **Can** match content across modalities (NL↔formula mapping is content-specific)
2. **Can** stay stable under surface form changes (paraphrase invariance)
3. **Can** retain structural operation-type information
4. **Cannot** detect logical correctness (correct and wrong formulas are equally close)

The positive results (Tests 1, 2, 4) overturn our earlier conclusion that
"VAE is blind to reasoning semantics." The negative result (Test 3) reveals
a real limitation: VAE captures WHAT is said, not WHETHER it is correct.

## Implication for RAFM

- **VAE can serve as a content-level anchor**: it can guide intermediate
  x-predictions toward latents that "look like" reasoning steps
- **VAE cannot serve as a correctness signal**: anchor loss alone won't
  distinguish right from wrong reasoning
- **Practical strategy**: use VAE-based anchor loss with modest λ (~0.1)
  to provide content guidance, while FM loss provides the correctness signal
- The anchor constrains the model to produce step-like latent structures;
  FM loss ensures those structures lead to correct answers
