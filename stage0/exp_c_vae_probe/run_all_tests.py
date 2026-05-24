"""
Experiment C — Final Design: 4 Tests

Test 1: Fair cross-modal gap
  Pos: NL(step_i) ↔ Formula(step_i)
  Neg: NL(step_i) ↔ Formula(step_j), i≠j, same problem
  Both cross-modal → fair comparison

Test 2: Paraphrase gap (template-based)
  Pos: NL_original(step_i) ↔ NL_rephrased(step_i)
  Neg: NL_original(step_i) ↔ NL_original(step_j), i≠j

Test 3: Logical error detection
  Correct:   NL(step_i) ↔ CorrectFormula(step_i)
  Error:     NL(step_i) ↔ WrongFormula(step_i)

Test 4: Operation-type classifier
  Label each step by its arithmetic operation type
  Predict label from VAE encoding
"""

import json, re, random, copy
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
random.seed(42)
np.random.seed(42)

# ─── Load VAE ───
print("Loading VAE...")
from cola_dlm import ColaTextVAEModel
from tokenizers import Tokenizer

vae = ColaTextVAEModel.from_pretrained(
    str(REPO / "hf_models/cola_dlm/cola_vae")).to(device)
vae.eval()
tokenizer = Tokenizer.from_file(str(REPO / "hf_models/tokenizer.json"))

# ─── Load data ───
with open("stage0/data/gsm8k_samples.json") as f:
    samples = json.load(f)
print(f"Loaded {len(samples)} GSM8K samples")

# ─── VAE encoding helper ───
def vae_encode(text):
    if not text or not text.strip():
        text = "empty"
    ids = tokenizer.encode(text).ids
    t = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    # Reshape to list of tensors for vae.encode
    with torch.no_grad():
        enc = vae.encode([t.squeeze(0)])
        latent = enc.latents_list[0]  # (seq_len, 16)
        return latent.mean(dim=0).cpu().numpy()  # (16,)

def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

# ═══════════════════════════════════════════
# TEST 1: Fair cross-modal gap
# ═══════════════════════════════════════════
print("\n" + "="*60)
print("TEST 1: Fair Cross-Modal Gap")
print("="*60)

pos_sims_t1, neg_sims_t1 = [], []

for s in samples:
    for si in range(s["n_steps"]):
        step = s["steps"][si]
        nl_text = step["nl_text"]
        formula = step["formula"]
        if not nl_text or not formula:
            continue

        nl_enc = vae_encode(nl_text)
        f_enc = vae_encode(formula)

        # Positive: NL(step_i) ↔ Formula(step_i)
        pos_sims_t1.append(cosine(nl_enc, f_enc))

        # Negative: NL(step_i) ↔ Formula(step_j) for a different step j
        for sj in range(s["n_steps"]):
            if si != sj and s["steps"][sj]["formula"]:
                f_j_enc = vae_encode(s["steps"][sj]["formula"])
                neg_sims_t1.append(cosine(nl_enc, f_j_enc))
                break  # 1 neg per pos to keep balanced

pos_mean_t1 = np.mean(pos_sims_t1)
neg_mean_t1 = np.mean(neg_sims_t1)
gap_t1 = pos_mean_t1 - neg_mean_t1
t_t1, p_t1 = stats.ttest_ind(pos_sims_t1, neg_sims_t1, equal_var=False)
d_t1 = gap_t1 / (np.sqrt((np.std(pos_sims_t1)**2 + np.std(neg_sims_t1)**2)/2) + 1e-8)

print(f"  Pos (NL↔Formula, same step): N={len(pos_sims_t1)}, mean={pos_mean_t1:.4f}")
print(f"  Neg (NL↔Formula, diff step): N={len(neg_sims_t1)}, mean={neg_mean_t1:.4f}")
print(f"  GAP = {gap_t1:.4f}  {'✅' if gap_t1 > 0.05 else '⚠️' if gap_t1 > 0.0 else '❌'}")
print(f"  t={t_t1:.2f}, p={p_t1:.6f}, d={d_t1:.3f}")

# ═══════════════════════════════════════════
# TEST 2: Template-based paraphrase gap
# ═══════════════════════════════════════════
print("\n" + "="*60)
print("TEST 2: Paraphrase Gap (template-based)")
print("="*60)

def template_paraphrase(text):
    """Simple rule-based paraphrasing for math steps."""
    # Reorder: "X did Y = Z" -> "Y = Z is what X did"
    # Number-to-word for small numbers
    num_map = {
        '1': 'one', '2': 'two', '3': 'three', '4': 'four',
        '5': 'five', '6': 'six', '7': 'seven', '8': 'eight',
        '9': 'nine', '10': 'ten', '12': 'twelve', '24': 'twenty-four',
        '48': 'forty-eight', '50': 'fifty', '60': 'sixty', '100': 'one hundred',
    }
    # Swap operator keywords
    op_map = {
        'divided by': 'over',
        'plus': 'added to',
        'times': 'multiplied by',
        'minus': 'less',
    }
    result = text
    for old, new in op_map.items():
        if old in result.lower():
            result = result.replace(old, new)
            break
    for num, word in num_map.items():
        # Only replace standalone numbers, not parts of larger numbers
        result = re.sub(rf'\b{num}\b', word, result, count=1)
    return result

pos_sims_t2, neg_sims_t2 = [], []

for s in samples[:150]:  # Use subset for efficiency
    for si in range(s["n_steps"]):
        step = s["steps"][si]
        nl_text = step["nl_text"]
        if len(nl_text) < 10:
            continue

        orig_enc = vae_encode(nl_text)
        rephrased = template_paraphrase(nl_text)
        if rephrased == nl_text:
            continue  # Skip if paraphrase is identical

        reph_enc = vae_encode(rephrased)

        # Positive: original ↔ rephrased
        pos_sims_t2.append(cosine(orig_enc, reph_enc))

        # Negative: original ↔ other step's original
        for sj in range(s["n_steps"]):
            if si != sj and s["steps"][sj]["nl_text"]:
                other_enc = vae_encode(s["steps"][sj]["nl_text"])
                neg_sims_t2.append(cosine(orig_enc, other_enc))
                break

pos_mean_t2 = np.mean(pos_sims_t2) if pos_sims_t2 else 0
neg_mean_t2 = np.mean(neg_sims_t2) if neg_sims_t2 else 0
gap_t2 = pos_mean_t2 - neg_mean_t2

if pos_sims_t2 and neg_sims_t2:
    t_t2, p_t2 = stats.ttest_ind(pos_sims_t2, neg_sims_t2, equal_var=False)
    d_t2 = gap_t2 / (np.sqrt((np.std(pos_sims_t2)**2 + np.std(neg_sims_t2)**2)/2) + 1e-8)
else:
    t_t2, p_t2, d_t2 = 0, 1, 0

print(f"  Pos (original↔paraphrase): N={len(pos_sims_t2)}, mean={pos_mean_t2:.4f}")
print(f"  Neg (original↔other step): N={len(neg_sims_t2)}, mean={neg_mean_t2:.4f}")
print(f"  GAP = {gap_t2:.4f}  {'✅' if gap_t2 > 0.05 else '⚠️' if gap_t2 > 0.0 else '❌'}")
if pos_sims_t2 and neg_sims_t2:
    print(f"  t={t_t2:.2f}, p={p_t2:.6f}, d={d_t2:.3f}")
# Show example
if pos_sims_t2:
    print(f"\n  Example paraphrase:")
    print(f"    Orig:  {s['steps'][0]['nl_text'][:100]}")
    print(f"    Para:  {template_paraphrase(s['steps'][0]['nl_text'])[:100]}")

# ═══════════════════════════════════════════
# TEST 3: Logical error detection
# ═══════════════════════════════════════════
print("\n" + "="*60)
print("TEST 3: Logical Error Detection")
print("="*60)

def create_wrong_formula(formula):
    """Create a logically wrong version by altering numbers or operators."""
    # Extract numbers
    nums = re.findall(r'\d+\.?\d*', formula)
    if len(nums) >= 2:
        # Swap two numbers
        i, j = 0, min(1, len(nums)-1)
        wrong = formula.replace(nums[i], 'TEMP', 1)
        wrong = wrong.replace(nums[j], nums[i], 1)
        wrong = wrong.replace('TEMP', nums[j], 1)
        return wrong
    elif len(nums) == 1:
        # Double the number
        val = float(nums[0])
        if val == int(val):
            wrong = formula.replace(nums[0], str(int(val * 2)), 1)
            return wrong
    # Replace operator
    for op, wrong_op in [('+', '-'), ('-', '+'), ('*', '/'), ('/', '*')]:
        if op in formula:
            return formula.replace(op, wrong_op, 1)
    return formula + " (wrong)"

correct_sims_t3, wrong_sims_t3 = [], []

for s in samples[:150]:
    for si in range(s["n_steps"]):
        step = s["steps"][si]
        nl_text = step["nl_text"]
        formula = step["formula"]
        if not nl_text or not formula:
            continue

        nl_enc = vae_encode(nl_text)
        correct_f_enc = vae_encode(formula)
        wrong_formula = create_wrong_formula(formula)
        wrong_f_enc = vae_encode(wrong_formula)

        correct_sims_t3.append(cosine(nl_enc, correct_f_enc))
        wrong_sims_t3.append(cosine(nl_enc, wrong_f_enc))

correct_mean_t3 = np.mean(correct_sims_t3)
wrong_mean_t3 = np.mean(wrong_sims_t3)
gap_t3 = correct_mean_t3 - wrong_mean_t3  # Positive = correct more similar than wrong

t_t3, p_t3 = stats.ttest_rel(correct_sims_t3, wrong_sims_t3)
d_t3 = gap_t3 / (np.sqrt((np.std(correct_sims_t3)**2 + np.std(wrong_sims_t3)**2)/2) + 1e-8)

print(f"  Correct (NL↔CorrectFormula): N={len(correct_sims_t3)}, mean={correct_mean_t3:.4f}")
print(f"  Wrong  (NL↔WrongFormula):    N={len(wrong_sims_t3)}, mean={wrong_mean_t3:.4f}")
print(f"  GAP (correct - wrong) = {gap_t3:.4f}  {'✅' if gap_t3 > 0.0 else '❌'}")
print(f"  Paired t-test: t={t_t3:.2f}, p={p_t3:.6f}, d={d_t3:.3f}")
if pos_sims_t1:
    print(f"\n  Example error creation:")
    ex_step = samples[0]["steps"][0]
    print(f"    Original formula: {ex_step['formula']}")
    print(f"    Wrong formula:    {create_wrong_formula(ex_step['formula'])}")

# ═══════════════════════════════════════════
# TEST 4: Operation-type classifier
# ═══════════════════════════════════════════
print("\n" + "="*60)
print("TEST 4: Operation-Type Classifier")
print("="*60)

def classify_operation(text):
    """Classify a reasoning step by its arithmetic operation type."""
    text_lower = text.lower()
    ops = []
    if re.search(r'\bdivide|division|over\b|/(?!=)|per\b', text_lower): ops.append('division')
    if re.search(r'\bmultiply|multiplication|times\b|\*|product|×', text_lower): ops.append('multiplication')
    if re.search(r'\badd(ed|ition)?\b|plus|sum|total\b|\+', text_lower): ops.append('addition')
    if re.search(r'\bsubtract|minus|less\b|difference\b|\-(?!\d)', text_lower): ops.append('subtraction')
    if re.search(r'\bpercent|%|ratio|proportion\b', text_lower): ops.append('ratio')

    if len(ops) == 0:
        return 'unknown'
    elif len(ops) == 1:
        return ops[0]
    else:
        return 'mixed'

# Label all steps
X_t4, y_t4_labels = [], []
for s in samples:
    for si in range(s["n_steps"]):
        nl = s["steps"][si]["nl_text"]
        if not nl:
            continue
        op_type = classify_operation(nl)
        enc = vae_encode(nl)
        X_t4.append(enc)
        y_t4_labels.append(op_type)

# Filter to classes with enough samples
from collections import Counter
label_counts = Counter(y_t4_labels)
valid_labels = {l for l, c in label_counts.items() if c >= 10}
print(f"  Operation type distribution:")
for l, c in label_counts.most_common():
    marker = " ✓" if l in valid_labels else " ✗ (too few)"
    print(f"    {l}: {c}{marker}")

# Keep only valid classes
X_filtered, y_filtered = [], []
for x, l in zip(X_t4, y_t4_labels):
    if l in valid_labels:
        X_filtered.append(x)
        y_filtered.append(l)

X = np.array(X_filtered)
# Map labels to indices
label_to_idx = {l: i for i, l in enumerate(sorted(valid_labels))}
y = np.array([label_to_idx[l] for l in y_filtered])

nc = len(valid_labels)
chance = 1.0 / nc

scaler = StandardScaler()
X_s = scaler.fit_transform(X)

clf = LogisticRegression(max_iter=2000, solver="lbfgs")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_s, y, cv=cv, scoring="accuracy")

clf.fit(X_s, y)
train_acc = clf.score(X_s, y)

print(f"\n  Classes: {nc}, chance={chance:.3f} ({chance*100:.1f}%)")
print(f"  5-fold CV accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
print(f"  Train accuracy: {train_acc:.4f}")
print(f"  Ratio vs chance: {scores.mean()/chance:.2f}x")
for i, s_val in enumerate(scores):
    print(f"    Fold {i+1}: {s_val:.4f}")
print(f"  {'✅' if scores.mean() > chance*2 else '⚠️' if scores.mean() > chance*1.3 else '❌'} "
      f"Operation-type signal in VAE latent")

# ─── SUMMARY ───
print("\n" + "="*60)
print("  EXPERIMENT C: SUMMARY")
print("="*60)
print(f"  Test 1 (Fair cross-modal gap):     gap={gap_t1:+.4f}  {'✅' if gap_t1 > 0.05 else '⚠️' if gap_t1 > 0.0 else '❌'}")
print(f"  Test 2 (Paraphrase gap):           gap={gap_t2:+.4f}  {'✅' if gap_t2 > 0.05 else '⚠️' if gap_t2 > 0.0 else '❌'}")
print(f"  Test 3 (Logical error detection):  gap={gap_t3:+.4f}  {'✅' if gap_t3 > 0.0 else '❌'}")
print(f"  Test 4 (Operation classifier):     acc={scores.mean():.4f} (chance={chance:.3f})  {'✅' if scores.mean() > chance*2 else '⚠️' if scores.mean() > chance*1.3 else '❌'}")

verdict = sum([
    gap_t1 > 0.05,
    gap_t2 > 0.05,
    gap_t3 > 0.0,
    scores.mean() > chance * 2,
])
print(f"\n  Verdict: {verdict}/4 tests passed")
if verdict >= 3:
    print(f"  → VAE appears usable for anchor targets")
elif verdict >= 1:
    print(f"  → VAE has partial semantic signal; weak anchor (low λ) may work")
else:
    print(f"  → VAE is semantically blind for reasoning; must switch anchor source")
