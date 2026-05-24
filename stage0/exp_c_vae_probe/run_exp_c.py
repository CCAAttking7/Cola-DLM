"""
Experiment C: VAE Semantic Discrimination Probe for Reasoning Steps

Tests whether Cola DLM's frozen VAE latent space can distinguish
different reasoning steps. Uses GSM8K data.

Positive pairs: natural language vs formula expression of the SAME step
Negative pairs: different steps (cross-problem and same-problem)
Hard negatives: logically altered versions of steps

Metrics:
  1. Cosine similarity gap: pos_mean - neg_mean
  2. Linear classifier accuracy: predict step index from VAE latent

Usage:
  python stage0/exp_c_vae_probe/run_exp_c.py
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy import stats

# Add cola_dlm to path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from cola_dlm import ColaTextVAEModel
from tokenizers import Tokenizer


# ============================================================
# 1. DATA: Load & Parse GSM8K steps
# ============================================================

def load_gsm8k(n_samples: int = 200):
    """Load GSM8K training data and parse reasoning steps."""
    df = pd.read_parquet(REPO / "stage0/data/gsm8k_train.parquet")
    print(f"Loaded {len(df)} GSM8K samples, using {n_samples}")

    samples = []
    for i in range(min(n_samples, len(df))):
        row = df.iloc[i]
        question = row["question"]
        answer = row["answer"]

        # Split reasoning from final answer
        parts = answer.split("####")
        reasoning = parts[0].strip() if len(parts) > 1 else answer
        final_answer = parts[1].strip() if len(parts) > 1 else ""

        # Parse steps: each non-empty line is a step
        lines = [l.strip() for l in reasoning.split("\n") if l.strip()]
        steps = []
        for line in lines:
            # Extract formula inside <<...>> and natural language outside
            formula_match = re.findall(r'<<(.+?)>>', line)
            formula = " ; ".join(formula_match) if formula_match else ""
            # Natural language: remove <<...>> sections
            nl_text = re.sub(r'<<.+?>>', '', line).strip()
            if nl_text or formula:
                steps.append({
                    "raw": line,
                    "nl_text": nl_text,
                    "formula": formula,
                })

        if len(steps) >= 2:
            samples.append({
                "id": i,
                "question": question,
                "steps": steps,
                "final_answer": final_answer,
                "n_steps": len(steps),
            })

    print(f"Parsed {len(samples)} samples with >= 2 steps")
    step_counts = [s["n_steps"] for s in samples]
    print(f"Steps per problem: min={min(step_counts)}, max={max(step_counts)}, "
          f"mean={np.mean(step_counts):.1f}, median={np.median(step_counts):.0f}")
    return samples


# ============================================================
# 2. ENCODE: VAE encoding of step texts
# ============================================================

def encode_steps(samples, vae, tokenizer, device):
    """Encode all reasoning steps with Cola DLM VAE."""
    print("\nEncoding steps with VAE...")

    all_latents = {}  # (sample_id, step_idx) -> latent tensor

    # Collect all step texts
    texts_to_encode = []
    keys = []
    for s in samples:
        for si, step in enumerate(s["steps"]):
            texts_to_encode.append(step["nl_text"])
            keys.append((s["id"], si))
            # Also encode formula if available
            if step["formula"]:
                texts_to_encode.append(step["formula"])
                keys.append((s["id"], si, "formula"))

    # Batch encode
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(texts_to_encode), batch_size):
            batch_texts = texts_to_encode[i:i + batch_size]
            batch_keys = keys[i:i + batch_size]

            # Tokenize
            input_ids_list = []
            for text in batch_texts:
                if not text.strip():
                    text = "empty"
                ids = tokenizer.encode(text).ids
                input_ids_list.append(torch.tensor(ids, dtype=torch.long, device=device))

            # VAE encode
            enc = vae.encode(input_ids_list)
            for j, (latent, key) in enumerate(zip(enc.latents_list, batch_keys)):
                # Mean pool over sequence dimension -> (16,) vector
                pooled = latent.mean(dim=0)  # (latent_dim,)
                all_latents[key] = pooled.cpu()

            if (i // batch_size) % 10 == 0:
                print(f"  Encoded {i}/{len(texts_to_encode)} texts...")

    print(f"  Done: {len(all_latents)} latents encoded")
    return all_latents


# ============================================================
# 3. PAIRS: Build positive / negative / hard-negative pairs
# ============================================================

def build_pairs(samples, all_latents):
    """Build evaluation pairs from encoded latents."""
    print("\nBuilding evaluation pairs...")

    pos_pairs = []  # (latent_a, latent_b, type)
    neg_pairs = []
    hard_neg_pairs = []

    for s in samples:
        n = s["n_steps"]
        for si in range(n):
            key_nl = (s["id"], si)
            key_formula = (s["id"], si, "formula")

            # --- Positive: NL vs Formula of same step ---
            if key_nl in all_latents and key_formula in all_latents:
                pos_pairs.append((
                    all_latents[key_nl], all_latents[key_formula],
                    f"step{si}_nl_vs_formula"
                ))

            # --- Negative: different steps from SAME problem ---
            for sj in range(n):
                if si != sj:
                    key_other = (s["id"], sj)
                    if key_nl in all_latents and key_other in all_latents:
                        neg_pairs.append((
                            all_latents[key_nl], all_latents[key_other],
                            f"same_prob_step{si}_vs_step{sj}"
                        ))

        # --- Negative: steps from DIFFERENT problems ---
        # Cross-problem: step i of problem A vs step j of problem B
        for si in range(min(n, 3)):  # First 3 steps
            key_a = (s["id"], si)
            if key_a not in all_latents:
                continue
            # Pair with a random other problem
            other = samples[(s["id"] + 1) % len(samples)]
            for sj in range(min(other["n_steps"], 3)):
                key_b = (other["id"], sj)
                if key_b in all_latents:
                    neg_pairs.append((
                        all_latents[key_a], all_latents[key_b],
                        f"cross_prob_{s['id']}_{other['id']}_s{si}_s{sj}"
                    ))
                    break  # Only 1 cross-pair per step

        # --- Hard Negative: logically altered step ---
        for si in range(min(n, 2)):
            step = s["steps"][si]
            if not step["formula"]:
                continue
            # Create a wrong version by flipping an operator
            wrong_formula = step["formula"].replace("+", "PLACEHOLDER")
            wrong_formula = wrong_formula.replace("-", "+")
            wrong_formula = wrong_formula.replace("PLACEHOLDER", "-")
            if wrong_formula != step["formula"]:
                # Encode on-the-fly? For now, skip — hard negatives
                # require model encoding which we'll do separately
                pass

    print(f"  Positive pairs: {len(pos_pairs)}")
    print(f"  Negative pairs: {len(neg_pairs)}")
    print(f"  Hard negative pairs: {len(hard_neg_pairs)}")

    return pos_pairs, neg_pairs, hard_neg_pairs


# ============================================================
# 4. ANALYSIS: Cosine gap + linear classifier
# ============================================================

def cosine_sim(a, b):
    """Cosine similarity between two tensors."""
    a_norm = a / (a.norm() + 1e-8)
    b_norm = b / (b.norm() + 1e-8)
    return (a_norm * b_norm).sum().item()


def analyze_cosine_gap(pos_pairs, neg_pairs):
    """Compute cosine similarity gap between positive and negative pairs."""
    print("\n" + "=" * 60)
    print("COSINE SIMILARITY GAP ANALYSIS")
    print("=" * 60)

    pos_sims = [cosine_sim(a, b) for a, b, _ in pos_pairs]
    neg_sims = [cosine_sim(a, b) for a, b, _ in neg_pairs]

    pos_mean = np.mean(pos_sims)
    pos_std = np.std(pos_sims)
    neg_mean = np.mean(neg_sims)
    neg_std = np.std(neg_sims)
    gap = pos_mean - neg_mean

    print(f"\n  Positive pairs (NL vs Formula, same step):")
    print(f"    N={len(pos_sims)}, mean={pos_mean:.4f}, std={pos_std:.4f}")
    print(f"\n  Negative pairs (different steps):")
    print(f"    N={len(neg_sims)}, mean={neg_mean:.4f}, std={neg_std:.4f}")
    print(f"\n  GAP: {gap:.4f}")

    # t-test
    t_stat, p_val = stats.ttest_ind(pos_sims, neg_sims, equal_var=False)
    print(f"  Welch t-test: t={t_stat:.2f}, p={p_val:.6f}")

    # Cohen's d
    pooled_std = np.sqrt((pos_std**2 + neg_std**2) / 2)
    cohens_d = gap / (pooled_std + 1e-8)
    print(f"  Cohen's d: {cohens_d:.3f}")

    # Interpretation
    print(f"\n  Interpretation:")
    if gap > 0.15:
        print(f"  ✅ Gap > 0.15 → VAE has GOOD semantic discrimination")
    elif gap > 0.05:
        print(f"  ⚠️  0.05 < Gap <= 0.15 → VAE has WEAK but present discrimination")
    else:
        print(f"  ❌ Gap < 0.05 → VAE does NOT distinguish reasoning steps")

    return pos_sims, neg_sims, gap


def train_step_classifier(samples, all_latents):
    """Train a linear classifier to predict step index from VAE latent."""
    print("\n" + "=" * 60)
    print("LINEAR CLASSIFIER: Step Index Prediction")
    print("=" * 60)

    X, y, problem_ids = [], [], []
    for s in samples:
        for si in range(min(s["n_steps"], 5)):  # Max 5 steps per problem
            key = (s["id"], si)
            if key in all_latents:
                X.append(all_latents[key].numpy())
                y.append(si)  # Step index is the label
                problem_ids.append(s["id"])

    X = np.array(X)
    y = np.array(y)

    print(f"\n  Dataset: {len(X)} samples, {len(set(y))} classes (step indices)")
    for si in sorted(set(y)):
        count = (y == si).sum()
        print(f"    Step {si}: {count} samples")

    # Normalize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Random baseline
    n_classes = len(set(y))
    chance = 1.0 / n_classes
    print(f"\n  Random chance: {chance:.3f} ({chance*100:.1f}%)")

    # Logistic Regression with 5-fold CV
    clf = LogisticRegression(max_iter=2000)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_scaled, y, cv=cv, scoring='accuracy')

    print(f"\n  5-fold CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")
    for i, s in enumerate(scores):
        print(f"    Fold {i+1}: {s:.4f}")

    # Train on full data for inspection
    clf.fit(X_scaled, y)
    train_acc = clf.score(X_scaled, y)
    print(f"\n  Training accuracy: {train_acc:.4f}")

    # Interpretation
    acc = scores.mean()
    if acc > chance * 3:
        print(f"\n  ✅ Accuracy {acc:.3f} >> chance {chance:.3f} → VAE has STRONG step discrimination")
    elif acc > chance * 1.5:
        print(f"\n  ⚠️  Accuracy {acc:.3f} > chance {chance:.3f} → VAE has WEAK step discrimination")
    else:
        print(f"\n  ❌ Accuracy {acc:.3f} ≈ chance {chance:.3f} → VAE does NOT distinguish steps")

    return scores, clf, scaler


# ============================================================
# MAIN
# ============================================================

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Repo: {REPO}")

    # Check VAE model
    vae_path = REPO / "hf_models/cola_dlm/cola_vae"
    tokenizer_path = REPO / "hf_models/tokenizer.json"
    if not vae_path.exists():
        print(f"ERROR: VAE not found at {vae_path}")
        return

    # 1. Load data
    samples = load_gsm8k(n_samples=200)
    with open(REPO / "stage0/data/gsm8k_samples.json", "w") as f:
        json.dump(samples, f, indent=2, default=str)
    print(f"Saved parsed samples to stage0/data/gsm8k_samples.json")

    # 2. Load VAE
    print(f"\nLoading VAE from {vae_path}...")
    vae = ColaTextVAEModel.from_pretrained(str(vae_path)).to(device)
    vae.eval()
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    print(f"VAE loaded. latent_dim={vae.latent_dim}, patch_size={vae.patch_size}")

    # 3. Encode steps
    all_latents = encode_steps(samples, vae, tokenizer, device)

    # Save latents for reuse
    latent_dict = {str(k): v.tolist() for k, v in all_latents.items()}
    with open(REPO / "stage0/data/vae_latents.json", "w") as f:
        json.dump(latent_dict, f)
    print(f"Saved latents to stage0/data/vae_latents.json")

    # 4. Build pairs
    pos_pairs, neg_pairs, hard_neg_pairs = build_pairs(samples, all_latents)

    # 5. Cosine gap analysis
    pos_sims, neg_sims, gap = analyze_cosine_gap(pos_pairs, neg_pairs)

    # 6. Linear classifier
    scores, clf, scaler = train_step_classifier(samples, all_latents)

    # 7. Summary
    print("\n" + "=" * 60)
    print("EXPERIMENT C: SUMMARY")
    print("=" * 60)
    print(f"\n  Cosine gap:    {gap:.4f}  {'✅' if gap > 0.05 else '❌'}")
    print(f"  Classifier CV:  {scores.mean():.4f}  {'✅' if scores.mean() > 0.25 else '❌'}")
    print(f"  VAE usable:     {'YES' if gap > 0.05 or scores.mean() > 0.25 else 'NEED FALLBACK'}")
    print(f"\n  Data saved under stage0/data/ and stage0/exp_c_vae_probe/")


if __name__ == "__main__":
    main()
