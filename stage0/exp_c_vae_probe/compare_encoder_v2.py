"""
Experiment C Extension v2: Fair Encoder Comparison

Key insight: NL vs formula is CROSS-MODAL comparison.
The right test for semantic discrimination is within-modality:
  - Same-step-position NL texts across different problems
  - Linear classifier: step index prediction from NL latents
"""

import json, numpy as np
from pathlib import Path
import sys, os

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
os.chdir(REPO)

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from scipy import stats
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load ---
with open("stage0/data/gsm8k_samples.json") as f:
    samples = json.load(f)

# Load VAE latents (keys are tuples like (sid, step_idx) or (sid, step_idx, "formula"))
with open("stage0/data/vae_latents.json") as f:
    vae_raw = json.load(f)
vae_latents = {}
for k, v in vae_raw.items():
    key = eval(k)  # e.g., (0, 0) or (0, 0, 'formula')
    vae_latents[key] = np.array(v)

# Load MiniLM latents
from sentence_transformers import SentenceTransformer
minilm = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))

# Re-encode with proper keys matching VAE format
print("Re-encoding with MiniLM (matching VAE key format)...")
texts_nl, keys_nl = [], []
texts_f, keys_f = [], []
for s in samples:
    for si, step in enumerate(s["steps"]):
        texts_nl.append(step["nl_text"])
        keys_nl.append((s["id"], si))
        if step["formula"]:
            texts_f.append(step["formula"])
            keys_f.append((s["id"], si, "formula"))

minilm_latents = {}
embs_nl = minilm.encode(texts_nl, batch_size=64, show_progress_bar=False,
                         convert_to_tensor=False)
for key, emb in zip(keys_nl, embs_nl):
    minilm_latents[key] = emb
embs_f = minilm.encode(texts_f, batch_size=64, show_progress_bar=False,
                        convert_to_tensor=False)
for key, emb in zip(keys_f, embs_f):
    minilm_latents[key] = emb

print(f"VAE latents:  {len(vae_latents)}")
print(f"MiniLM latents: {len(minilm_latents)}")


def cosine_sim(a, b):
    return float(np.dot(a / (np.linalg.norm(a)+1e-8),
                        b / (np.linalg.norm(b)+1e-8)))


def within_modality_gap(latents, label):
    """Proper within-modality test:
    Positive: same step_index from DIFFERENT problems (both NL)
      → tests if step position carries consistent semantic signature
    Negative: different step_index (NL)
      → tests if encodings of different positions are separable
    """
    # Group latents by step index
    by_step = {}
    for key, v in latents.items():
        if len(key) == 2:
            sid, si = key
            if isinstance(si, int) and si < 5:
                by_step.setdefault(si, []).append(v)

    print(f"\n  [{label}] Step distribution:")
    for si in sorted(by_step.keys()):
        print(f"    Step {si}: {len(by_step[si])} samples")

    # Positive: same step position, different problems
    pos_sims = []
    for si, vecs in by_step.items():
        for i in range(len(vecs)):
            for j in range(i+1, min(i+10, len(vecs))):
                pos_sims.append(cosine_sim(vecs[i], vecs[j]))

    # Negative: different step positions
    neg_sims = []
    steps_sorted = sorted(by_step.keys())
    for a_idx, si_a in enumerate(steps_sorted):
        for si_b in steps_sorted[a_idx+1:]:
            for va in by_step[si_a][:30]:
                for vb in by_step[si_b][:30]:
                    neg_sims.append(cosine_sim(va, vb))

    pos_mean, pos_std = np.mean(pos_sims), np.std(pos_sims)
    neg_mean, neg_std = np.mean(neg_sims), np.std(neg_sims)
    gap = pos_mean - neg_mean

    t_stat, p_val = stats.ttest_ind(pos_sims, neg_sims, equal_var=False)
    pooled_std = np.sqrt((pos_std**2 + neg_std**2) / 2)
    d = gap / (pooled_std + 1e-8)

    print(f"    Pos (same step pos, diff prob): N={len(pos_sims)}, mean={pos_mean:.4f}, std={pos_std:.4f}")
    print(f"    Neg (diff step pos):            N={len(neg_sims)}, mean={neg_mean:.4f}, std={neg_std:.4f}")
    print(f"    GAP: {gap:.4f}  {'✅ >0' if gap > 0 else '❌ <=0'}")
    print(f"    t={t_stat:.2f}, p={p_val:.6f}, d={d:.3f}")
    return gap


def step_classifier(latents, label):
    """Predict step index from NL latent."""
    X, y = [], []
    for key, v in latents.items():
        if len(key) == 2:
            sid, si = key
            if isinstance(si, int) and si < 5:
                X.append(v)
                y.append(si)

    X = np.array(X)
    y = np.array(y)
    nc = len(set(y))
    chance = 1.0 / nc

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_s, y, cv=cv, scoring="accuracy")

    clf.fit(X_s, y)
    train_acc = clf.score(X_s, y)

    print(f"    Classifier: N={len(X)}, classes={nc}, chance={chance:.3f}")
    print(f"    CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
    print(f"    Train accuracy: {train_acc:.4f}")
    print(f"    Ratio vs chance: {scores.mean()/chance:.2f}x")
    return scores.mean()


# --- RUN ---
print("\n" + "="*60)
print("  ENCODER COMPARISON (corrected design)")
print("="*60)

vae_gap = within_modality_gap(vae_latents, "VAE (16d)")
minilm_gap = within_modality_gap(minilm_latents, "MiniLM (384d)")

vae_clf = step_classifier(vae_latents, "VAE")
minilm_clf = step_classifier(minilm_latents, "MiniLM")

print("\n" + "="*60)
print("  FINAL COMPARISON")
print("="*60)
print(f"  {'Metric':<32} {'VAE (16d)':<16} {'MiniLM (384d)':<16}")
print(f"  {'-'*60}")
print(f"  {'Within-modality gap':<32} {vae_gap:<16.4f} {minilm_gap:<16.4f}")
print(f"  {'Classifier CV acc':<32} {vae_clf:<16.4f} {minilm_clf:<16.4f}")
print(f"  {'Gap delta (MiniLM-VAE)':<32} {minilm_gap - vae_gap:>16.4f}")
print(f"  {'Clf delta (MiniLM-VAE)':<32} {minilm_clf - vae_clf:>16.4f}")

# Interpretation
if minilm_clf > vae_clf * 1.5:
    print(f"\n  ✅ MiniLM significantly outperforms VAE → external encoder is the right path")
elif minilm_clf > vae_clf:
    print(f"\n  ⚠️  MiniLM modestly better than VAE → adapter needed, but direction is correct")
else:
    print(f"\n  ❌ MiniLM no better than VAE → problem is harder than encoder choice")
