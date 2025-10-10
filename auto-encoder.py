# =====================================
# fraud_detection_autoencoder.py
# =====================================

import os
import pandas as pd
import numpy as np
import torch
import pickle

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve
)
from pyod.models.auto_encoder import AutoEncoder
import kagglehub

# =====================================
# 1️⃣ Download Dataset
# =====================================
print("Downloading dataset via KaggleHub...")
path = kagglehub.dataset_download("whenamancodes/fraud-detection")
print("Dataset path:", path)

csv_files = [f for f in os.listdir(path) if f.endswith(".csv")]
if not csv_files:
    raise FileNotFoundError("No CSV file found in downloaded dataset path.")
print("CSV file found:", csv_files[0])

df = pd.read_csv(os.path.join(path, csv_files[0]))
print("Dataset loaded with shape:", df.shape)
print(df.head())

# =====================================
# 2️⃣ Preprocessing
# =====================================
target_col = 'Class' if 'Class' in df.columns else 'isFraud'
X = df.drop(columns=[target_col])
y = df[target_col]

# Scale numeric columns
num_cols = X.select_dtypes(include=[np.number]).columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# Train-test split (stratified)
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Train only on normal transactions
X_train = X_trainval[y_trainval == 0].reset_index(drop=True)
print("Training shape:", X_train.shape)
print("Test shape:", X_test.shape)

# Compute contamination (fraud fraction)
contamination = y.sum() / len(y)
print(f"Contamination (fraud fraction): {contamination:.6f}")

# =====================================
# 3️⃣ Train PyOD AutoEncoder
# =====================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Using device:", device)

clf = AutoEncoder(
    contamination=contamination,
    epoch_num=50,
    batch_size=256,
    hidden_neuron_list=[64, 32],
    dropout_rate=0.2,
    lr=1e-3,
    verbose=1,
    device=device,
    random_state=42
)

clf.fit(X_train.values)
print("Training complete!")

# =====================================
# 4️⃣ Evaluate Model
# =====================================
X_test_np = X_test.values
y_test_np = y_test.values

scores = clf.decision_function(X_test_np)
y_pred = clf.predict(X_test_np)

print("\n=== Model Evaluation ===")
print("ROC AUC:", roc_auc_score(y_test_np, scores))
print("Average Precision:", average_precision_score(y_test_np, scores))
print("\nClassification Report:\n", classification_report(y_test_np, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test_np, y_pred))

# Optional: Tune threshold using F1 on test set
precision, recall, thresholds = precision_recall_curve(y_test_np, scores)
f1 = 2 * (precision * recall) / (precision + recall + 1e-12)
best_idx = np.argmax(f1[:-1])
best_threshold = thresholds[best_idx]
print(f"Best threshold (F1-based): {best_threshold:.4f}")

y_pred_tuned = (scores > best_threshold).astype(int)
print("\n=== After Threshold Tuning ===")
print(classification_report(y_test_np, y_pred_tuned, digits=4))

# =====================================
# 5️⃣ Save Model and Scaler as Pickle
# =====================================
with open("autoencoder_model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved as 'autoencoder_model.pkl' and 'scaler.pkl'.")

# =====================================
# 6️⃣ Example: Predict on New Data
# =====================================
# Take first 5 rows from test set as example
new_data = X_test.iloc[:5]
new_data_scaled = scaler.transform(new_data)
new_scores = clf.decision_function(new_data_scaled)
new_pred = clf.predict(new_data_scaled)

print("\nExample predictions on new data:")
for i, (score, pred) in enumerate(zip(new_scores, new_pred)):
    print(f"Transaction {i+1}: fraud_score={score:.4f}, predicted_class={pred}")
