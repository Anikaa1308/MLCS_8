# MLCS_8
# Experiment 8: Investigation of Challenges in Malware Static & Dynamic Analysis
# ML-Based Malware Classification + Challenge Investigation

import pandas as pd import numpy as np
import matplotlib.pyplot as plt import seaborn as sns
from sklearn.model_selection import train_test_split from sklearn.preprocessing import StandardScaler from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
accuracy_score, precision_score,
recall_score, f1_score)

# ============================================
# PART 1 & 2: Static & Dynamic Analysis (Theory + Observations) # ============================================
print("=" * 60)
print("PART 1: Static Analysis Challenges") print("=" * 60)

static_challenges = {
"Obfuscation": "Malware authors rename variables, insert junk code, and flatten control flow to hide logic. Makes string extraction and disassembly unreliable.",
"Packing": "Packers like UPX compress/encrypt the binary. Unpacked code is only visible at runtime, so static tools see only the unpacker stub.",


"Encryption": "Encrypted payloads appear as random data. Static tools cannot read strings, imports, or code without the decryption key.",
"Anti-disassembly": "Techniques like opaque predicates and misaligned instructions confuse disassemblers (Ghidra/IDA), producing incorrect control flow graphs."
}

for challenge, desc in static_challenges.items(): print(f"\n	{challenge}:")
print(f"	{desc}")

print("\n" + "=" * 60)
print("PART 2: Dynamic Analysis Challenges") print("=" * 60)

dynamic_challenges = {
"Sandbox detection": "Malware checks for VM artifacts (registry keys, MAC addresses, process names like VBoxService). If detected, it exits or behaves benignly.",
"Delayed execution": "Malware sleeps for minutes/hours before executing payload. Short sandbox observation windows miss the malicious behavior entirely.",
"Environment awareness": "Malware checks screen resolution, mouse movement, installed software, or user interaction before activating. Automated sandboxes fail these checks.",
"Encrypted traffic": "C2 communication over HTTPS/TLS makes network traffic analysis ineffective. Payload and commands are hidden inside encrypted channels."
}

for challenge, desc in dynamic_challenges.items(): print(f"\n	{challenge}:")
print(f"	{desc}")

# ============================================
# PART 3: ML Model — Training + Challenge Investigation # ============================================
print("\n" + "=" * 60)


print("PART 3: ML-Based Malware Detection + Challenge Investigation") print("=" * 60)

# Generate synthetic malware dataset (simulating PE header features)
np.random.seed(42) n_samples = 2000

# Benign samples
benign = pd.DataFrame({
'file_size': np.random.normal(50000, 15000, n_samples), 'num_imports': np.random.normal(30, 10, n_samples), 'num_sections': np.random.choice([3, 4, 5, 6], n_samples), 'entropy': np.random.normal(5.5, 0.8, n_samples),
'has_debug': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
'has_signature': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]), 'suspicious_api_count': np.random.poisson(2, n_samples),
'packed': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
'label': 0
})

# Malware samples
malware = pd.DataFrame({
'file_size': np.random.normal(25000, 10000, n_samples), 'num_imports': np.random.normal(15, 8, n_samples), 'num_sections': np.random.choice([2, 3, 7, 8, 9], n_samples), 'entropy': np.random.normal(7.2, 0.5, n_samples),
'has_debug': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
'has_signature': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]), 'suspicious_api_count': np.random.poisson(8, n_samples),
'packed': np.random.choice([0, 1], n_samples, p=[0.4, 0.6]),
'label': 0
})
malware['label'] = 1

df = pd.concat([benign, malware], ignore_index=True).sample(frac=1, random_state=42)
df['file_size'] = df['file_size'].clip(lower=1000)



print(f"\nDataset: {df.shape[0]} samples, {df.shape[1]-1} features") print(f"Class Distribution:\n{df['label'].value_counts().rename({0:'Benign', 1:'Malware'})}")

# Split and train
X = df.drop('label', axis=1) y = df['label']
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train) X_test_sc = scaler.transform(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42) rf.fit(X_train_sc, y_train)
y_pred = rf.predict(X_test_sc)

acc = accuracy_score(y_test, y_pred) prec = precision_score(y_test, y_pred) rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\n=== Original Model Performance ===") print(f"Accuracy:	{acc:.4f}") print(f"Precision: {prec:.4f}") print(f"Recall:	{rec:.4f}")
print(f"F1-Score:	{f1:.4f}") print(classification_report(y_test, y_pred, target_names=['Benign','Malware']))

# Confusion Matrix
fig, axes = plt.subplots(1, 3, figsize=(18, 5))


sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues',
xticklabels=['Benign','Malware'], yticklabels=['Benign','Malware'], ax=axes[0]) axes[0].set_title("Original Model") axes[0].set_xlabel("Predicted") axes[0].set_ylabel("Actual")

# ============================================
# CHALLENGE TEST 1: Obfuscated Samples (add noise to features) # ============================================
print("\n=== Challenge 1: Obfuscated/Modified Samples ===") X_test_noisy = X_test.copy()
X_test_noisy['entropy'] = X_test_noisy['entropy'] + np.random.normal(0, 1.5, len(X_test_noisy))
X_test_noisy['suspicious_api_count'] = (X_test_noisy['suspicious_api_count'] * 0.5).astype(int) X_test_noisy['packed'] = 0	# Simulate unpacked versions

X_test_noisy_sc = scaler.transform(X_test_noisy) y_pred_noisy = rf.predict(X_test_noisy_sc) acc_noisy = accuracy_score(y_test, y_pred_noisy)

print(f"Accuracy on obfuscated samples: {acc_noisy:.4f} (drop: {acc - acc_noisy:.4f})")
print(f"Misclassified: {(y_test != y_pred_noisy).sum()} out of
{len(y_test)}")

sns.heatmap(confusion_matrix(y_test, y_pred_noisy), annot=True, fmt='d', cmap='Oranges',
xticklabels=['Benign','Malware'], yticklabels=['Benign','Malware'], ax=axes[1]) axes[1].set_title("After Obfuscation (Noisy Features)") axes[1].set_xlabel("Predicted") axes[1].set_ylabel("Actual")

# ============================================


# CHALLENGE TEST 2: Feature Sensitivity (remove top features) # ============================================
print("\n=== Challenge 2: Feature Sensitivity ===") importances = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False) print("Feature Importances:")
print(importances)

# Remove top 2 features and retrain
drop_feats = importances.head(2).index.tolist() print(f"\nRemoving top features: {drop_feats}")

X_train_reduced = pd.DataFrame(X_train_sc, columns=feature_names).drop(columns=drop_feats) X_test_reduced = pd.DataFrame(X_test_sc, columns=feature_names).drop(columns=drop_feats)

rf_reduced = RandomForestClassifier(n_estimators=100, random_state=42) rf_reduced.fit(X_train_reduced, y_train)
y_pred_reduced = rf_reduced.pre# Feature importance plot importances.sort_values().plot(kind='barh', color='steelblue', edgecolor='black', figsize=(8, 5))
plt.title("Feature Importances — Random Forest") plt.xlabel("Importance")
plt.tight_layout() plt.show()

# Summary Table
print("\n=== Summary of Challenge Investigation ===") summary = pd.DataFrame({
'Scenario': ['Original Model', 'Obfuscated Samples', 'Top Features Removed'],
'Accuracy': [f"{acc:.4f}", f"{acc_noisy:.4f}", f"{acc_reduced:.4f}"],
'Accuracy Drop': ["-", f"{acc - acc_noisy:.4f}", f"{acc - acc_reduced:.4f}"]
})
print(summary.to_string(index=False))
