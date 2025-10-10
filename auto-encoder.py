# =====================================
# fraud_detection_autoencoder.py
# =====================================

#imports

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
# Downlaods the kaggle dataset and loads them as dataframe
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
# Preprocessing the kaggle dataset and ensuring there are no leakage or Splits
# =====================================
target_col = 'Class' if 'Class' in df.columns else 'isFraud'
X = df.drop(columns=[target_col])
y = df[target_col]

# Identify numeric columns for scaling
num_cols = X.select_dtypes(include=[np.number]).columns

# First split: hold-out test set
X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Second split: validation set from trainval for threshold tuning
X_tr, X_val, y_tr, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=42
)

# Fit scaler on TRAIN ONLY; transform train, val, and test
scaler = StandardScaler().fit(X_tr[num_cols])
X_tr = X_tr.copy(); X_val = X_val.copy(); X_test = X_test.copy()
X_tr.loc[:, num_cols] = scaler.transform(X_tr[num_cols])
X_val.loc[:, num_cols] = scaler.transform(X_val[num_cols])
X_test.loc[:, num_cols] = scaler.transform(X_test[num_cols])

# Train only on normal transactions from TRAIN split
X_tr_norm = X_tr[y_tr == 0].reset_index(drop=True)
print("Training shape:", X_tr_norm.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

# Compute contamination (fraud fraction) from TRAINVAL only
contamination = y_trainval.mean()
print(f"Contamination (trainval fraud fraction): {contamination:.6f}")

# =====================================
# Train the AutoEncoder model using PyOD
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

clf.fit(X_tr_norm.values)
print("Training complete!")

# =====================================
# 4️⃣ Evaluate Model (default threshold)
# =====================================
X_test_np = X_test.values
y_test_np = y_test.values

test_scores = clf.decision_function(X_test_np)
y_pred_default = clf.predict(X_test_np)

print("\n=== Model Evaluation (Default Threshold) ===")
print("ROC AUC:", roc_auc_score(y_test_np, test_scores))
print("Average Precision:", average_precision_score(y_test_np, test_scores))
print("\nClassification Report (Default):\n", classification_report(y_test_np, y_pred_default))
print("Confusion Matrix (Default):\n", confusion_matrix(y_test_np, y_pred_default))

# Tune threshold on VALIDATION set using F1, then evaluate tuned on TEST
X_val_np = X_val.values
y_val_np = y_val.values
precision, recall, thresholds = precision_recall_curve(y_val_np, clf.decision_function(X_val_np))
f1 = 2 * (precision * recall) / (precision + recall + 1e-12)
best_idx = np.argmax(f1[:-1])
best_threshold = float(thresholds[best_idx])
print(f"Best threshold from validation (F1-based): {best_threshold:.4f}")

y_pred_tuned = (test_scores > best_threshold).astype(int)
print("\n=== After Threshold Tuning (Validated) ===")
print(classification_report(y_test_np, y_pred_tuned, digits=4))
print("Confusion Matrix (Tuned):\n", confusion_matrix(y_test_np, y_pred_tuned))

# Persist tuned threshold on the model for future use
clf.threshold_ = best_threshold

# =====================================
# 5️⃣ Save Model and Scaler as Pickle
# =====================================
with open("autoencoder_model.pkl", "wb") as f:
    pickle.dump(clf, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Model and scaler saved as 'autoencoder_model.pkl' and 'scaler.pkl'.")

# =====================================
#  trying to predict on new data
# =====================================
# Take first 5 rows from test set as example
# new_data = X_test.iloc[:5]
# new_data_scaled = scaler.transform(new_data)
# new_scores = clf.decision_function(new_data_scaled)
# new_pred = clf.predict(new_data_scaled)

# print("\nExample predictions on new data:")
# for i, (score, pred) in enumerate(zip(new_scores, new_pred)):
#     print(f"Transaction {i+1}: fraud_score={score:.4f}, predicted_class={pred}")
