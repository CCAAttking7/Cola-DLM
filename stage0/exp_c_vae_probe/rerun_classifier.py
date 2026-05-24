import json, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler

with open("stage0/data/vae_latents.json") as f:
    latent_dict = json.load(f)
with open("stage0/data/gsm8k_samples.json") as f:
    samples = json.load(f)

X, y = [], []
for s in samples:
    for si in range(min(s["n_steps"], 5)):
        key = str((s["id"], si))
        if key in latent_dict:
            X.append(latent_dict[key])
            y.append(si)

X = np.array(X)
y = np.array(y)
print(f"Samples: {len(X)}, classes: {len(set(y))}")
for si in sorted(set(y)):
    print(f"  Step {si}: {(y==si).sum()}")

scaler = StandardScaler()
X_s = scaler.fit_transform(X)

# Try solver
clf = LogisticRegression(max_iter=2000, solver="lbfgs")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(clf, X_s, y, cv=cv, scoring="accuracy")
folds_str = ", ".join([f"{s:.4f}" for s in scores])
print(f"CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
print(f"Folds: {folds_str}")

chance = 1.0 / len(set(y))
print(f"Chance: {chance:.3f} ({chance*100:.1f}%)")
print(f"Ratio: {scores.mean()/chance:.2f}x chance")

# Also test: use problem ID as group, leave-one-problem-out?
# For now, also report train accuracy for reference
clf.fit(X_s, y)
train_acc = clf.score(X_s, y)
print(f"Train accuracy: {train_acc:.4f}")

# Confusion matrix
from sklearn.metrics import confusion_matrix
y_pred = clf.predict(X_s)
cm = confusion_matrix(y, y_pred)
print(f"Confusion matrix (train):\n{cm}")
