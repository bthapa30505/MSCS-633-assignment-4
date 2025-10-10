import pickle
import pandas as pd
import os
import kagglehub


def load_artifacts(scaler_path: str = "scaler.pkl", model_path: str = "autoencoder_model.pkl"):
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return scaler, model



def main():
    scaler, model = load_artifacts()

    # Load Kaggle dataset once for downstream evaluations
    kaggle_path = kagglehub.dataset_download("whenamancodes/fraud-detection")
    csv_files = [f for f in os.listdir(kaggle_path) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in downloaded dataset path.")
    df_full = pd.read_csv(os.path.join(kaggle_path, csv_files[0]))

    target_col = 'Class' if 'Class' in df_full.columns else 'isFraud'
    feature_columns_kaggle = [c for c in df_full.columns if c != target_col]

    # =============================
    # Kaggle 100-row evaluation
    # =============================
    print("\nLoading 100 rows from Kaggle dataset (≈95 normal + 5 fraud rows)...")
    # ensure we pull new slices to avoid overlap with the first 5
    normal_100 = df_full[df_full[target_col] == 0].head(95)
    fraud_100 = df_full[df_full[target_col] == 1].head(5)
    df_100 = pd.concat([normal_100, fraud_100], ignore_index=True)

    X_100 = df_100[feature_columns_kaggle]
    y_100 = df_100[target_col].to_numpy()
    X_100_scaled = scaler.transform(X_100[feature_columns_kaggle])
    scores_100 = model.decision_function(X_100_scaled)

    # =============================
    # Threshold override experiment
    # =============================
    override_threshold = 6.0  # trying lower than model threshold (~12)
    preds_override = (scores_100 > override_threshold).astype(int)

    from sklearn.metrics import classification_report, confusion_matrix
    print("\n=== 100-row Evaluation (Override Threshold) ===")
    print(f"Override threshold: {override_threshold}")
    print("Confusion (override):\n", confusion_matrix(y_100, preds_override))
    print(classification_report(y_100, preds_override, digits=4))


if __name__ == "__main__":
    main()


