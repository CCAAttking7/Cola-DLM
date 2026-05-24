"""
Experiment C Extension: External Encoder Comparison

Encodes the same GSM8K steps with all-MiniLM-L6-v2 (384d sentence encoder)
and compares semantic discrimination vs Cola DLM VAE (16d).

Metrics:
  1. Cosine similarity gap (pos - neg)
  2. Linear classifier accuracy
"""

import json
import numpy as np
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
print(f"Device: {device}")

# --- Load data ---
with open("stage0/data/gsm8k_samples.json") as f:
    samples = json.load(f)

print(f"Loaded {len(samples)} GSM8K samples")

# --- Load MiniLM ---
print("\nLoading all-MiniLM-L6-v2...")
from sentence_transformers import SentenceTransformer
minilm = SentenceTransformer("all-MiniLM-L6-v2", device=str(device))
print(f"MiniLM loaded. dim={minilm.get_sentence_embedding_dimension()}")

# --- Encode steps ---
print("\nEncoding steps with MiniLM...")
minilm_latents = {}
texts, keys = [], []
for s in samples:
    for si, step in enumerate(s["steps"]):
        texts.append(step["nl_text"])
        keys.append((s["id"], si, "nl"))
        if step["formula"]:
            texts.append(step["formula"])
            keys.append((s["id"], si, "formula"))

embeddings = minilm.encode(texts, batch_size=64, show_progress_bar=True,
                           convert_to_tensor=True, normalize_embeddings=False)

for key, emb in zip(keys, embeddings):
    minilm_latents[key] = emb.cpu().numpy()

print(f"Encoded {len(minilm_latents)} texts with MiniLM")

# --- VAE latents for comparison ---
with open("stage0/data/vae_latents.json") as f:
    vae_latents_raw = json.load(f)
vae_latents = {}
for k, v in vae_latents_raw.items():
    key = eval(k)
    vae_latents[key] = np.array(v)


# --- Cosine gap analysis ---
def cosine_sim(a, b):
    a_norm = a / (np.linalg.norm(a) + 1e-8)
    b_norm = b / (np.linalg.norm(b) + 1e-8)
    return float(np.dot(a_norm, b_norm))


def analyze_gap(latents, label, is_vae_key=False):
    """Compute cosine gap for an encoder's latents."""
    pos_sims, neg_sims = [], []

    for s in samples:
        n = s["n_steps"]
        # Positive: NL vs Formula of same step
        for si in range(n):
            key_nl = (s["id"], si, "nl")
            key_f = (s["id"], si, "formula")
            if key_nl in latents and key_f in latents:
                pos_sims.append(cosine_sim(latents[key_nl], latents[key_f]))

        # Negative: different steps (same problem)
        for si in range(n):
            key_a = (s["id"], si, "nl")
            if key_a not in latents:
                continue
            for sj in range(n):
                if si != sj:
                    key_b = (s["id"], sj, "nl")
                    if key_b in latents:
                        neg_sims.append(cosine_sim(latents[key_a], latents[key_b]))
                        break  # one per pair to avoid explosion

    pos_mean = np.mean(pos_sims)
    pos_std = np.std(pos_sims)
    neg_mean = np.mean(neg_sims)
    neg_std = np.std(neg_sims)
    gap = pos_mean - neg_mean

    t_stat, p_val = stats.ttest_ind(pos_sims, neg_sims, equal_var=False)
    pooled_std = np.sqrt((pos_std**2 + neg_std**2) / 2)
    cohens_d = gap / (pooled_std + 1e-8)

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Pos pairs:  N={len(pos_sims)}, mean={pos_mean:.4f}, std={pos_std:.4f}")
    print(f"  Neg pairs:  N={len(neg_sims)}, mean={neg_mean:.4f}, std={neg_std:.4f}")
    print(f"  GAP:        {gap:.4f}  {'✅' if gap > 0.05 else '❌'}")
    print(f"  t-test:     t={t_stat:.2f}, p={p_val:.6f}")
    print(f"  Cohen's d:  {cohens_d:.3f}")

    return pos_mean, neg_mean, gap


def train_classifier(latents, label):
    """Linear classifier to predict step index from latent."""
    X, y = [], []
    for s in samples:
        for si in range(min(s["n_steps"], 5)):
            key = (s["id"], si, "nl")
            if key in latents:
                X.append(latents[key])
                y.append(si)

    X = np.array(X)
    y = np.array(y)
    n_classes = len(set(y))
    chance = 1.0 / n_classes

    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X_s, y, cv=cv, scoring="accuracy")

    # Train accuracy
    clf.fit(X_s, y)
    train_acc = clf.score(X_s, y)

    print(f"\n  Classifier ({label}):")
    print(f"    Samples: {len(X)}, classes: {n_classes}")
    print(f"    CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
    print(f"    Train accuracy: {train_acc:.4f}")
    print(f"    Chance: {chance:.3f} ({chance*100:.1f}%)")
    print(f"    Ratio vs chance: {scores.mean()/chance:.2f}x")

    return scores.mean(), train_acc


# --- Run comparison ---
print("\n" + "="*60)
print("  ENCODER COMPARISON: VAE (16d) vs MiniLM (384d)")
print("="*60)

vae_gap = analyze_gap(vae_latents, "Cola DLM VAE (16d)")
minilm_gap = analyze_gap(minilm_latents, "all-MiniLM-L6-v2 (384d)")

vae_clf, vae_train = train_classifier(vae_latents, "VAE")
minilm_clf, minilm_train = train_classifier(minilm_latents, "MiniLM")

# --- Summary ---
print("\n" + "="*60)
print("  FINAL COMPARISON")
print("="*60)
print(f"  {'Metric':<30} {'VAE (16d)':<18} {'MiniLM (384d)':<18}")
print(f"  {'-'*60}")
print(f"  {'Cosine Gap (pos-neg)':<30} {vae_gap[2]:<18.4f} {minilm_gap[2]:<18.4f}")
print(f"  {'Classifier CV acc':<30} {vae_clf:<18.4f} {minilm_clf:<18.4f}")
print(f"  {'Classifier train acc':<30} {vae_train:<18.4f} {minilm_train:<18.4f}")
print(f"\n  ➤ MiniLM gap delta over VAE: {minilm_gap[2] - vae_gap[2]:.4f}")
print(f"  ➤ MiniLM clf delta over VAE: {minilm_clf - vae_clf:.4f}")

if minilm_gap[2] > 0.1:
    print(f"\n  ✅ MiniLM shows CLEAR semantic discrimination → external encoder is viable")
elif minilm_gap[2] > 0.05:
    print(f"\n  ⚠️  MiniLM shows WEAK discrimination → may need adapter finetuning")
else:
    print(f"\n  ❌ Even MiniLM struggles → problem is harder than expected")
