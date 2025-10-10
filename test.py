import pickle
import pandas as pd
import numpy as np
import os
import kagglehub


def load_artifacts(scaler_path: str = "scaler.pkl", model_path: str = "autoencoder_model.pkl"):
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    return scaler, model


def build_sample_dataframe() -> pd.DataFrame:
    # Sample rows copied from the head of the original Kaggle Credit Card Fraud dataset (Class removed)
    # Columns must match training order: Time, V1..V28, Amount
    feature_columns = [
        "Time",
        *[f"V{i}" for i in range(1, 29)],
        "Amount",
    ]

    samples = [
        {
            "Time": 0.0,
            "V1": -1.3598071336738,
            "V2": -0.0727811733098497,
            "V3": 2.53634673796914,
            "V4": 1.37815522427443,
            "V5": -0.338320769942518,
            "V6": 0.462387777762292,
            "V7": 0.239598554061257,
            "V8": 0.0986979012610507,
            "V9": 0.363786969611213,
            "V10": 0.0907941719789316,
            "V11": -0.551599533260813,
            "V12": -0.617800855762348,
            "V13": -0.991389847235408,
            "V14": -0.311169353699879,
            "V15": 1.46817697209427,
            "V16": -0.470400525259478,
            "V17": 0.207971241929242,
            "V18": 0.0257905801985591,
            "V19": 0.403992960255733,
            "V20": 0.251412098239705,
            "V21": -0.018306777944153,
            "V22": 0.277837575558899,
            "V23": -0.110473910188767,
            "V24": 0.0669280749146731,
            "V25": 0.128539358273528,
            "V26": -0.189114843888824,
            "V27": 0.133558376740387,
            "V28": -0.0210530534538215,
            "Amount": 149.62,
        },
        {
            "Time": 0.0,
            "V1": 1.19185711131486,
            "V2": 0.26615071205963,
            "V3": 0.16648011335321,
            "V4": 0.448154078460911,
            "V5": 0.0600176492822243,
            "V6": -0.0823608088155687,
            "V7": -0.0788029833323113,
            "V8": 0.0851016549148105,
            "V9": -0.255425128109186,
            "V10": -0.166974414004614,
            "V11": 1.61272666105479,
            "V12": 1.06523531137287,
            "V13": 0.48909501589608,
            "V14": -0.143772296441519,
            "V15": 0.635558093258208,
            "V16": 0.463917041022171,
            "V17": -0.114804663102346,
            "V18": -0.183361270123994,
            "V19": -0.145783041325259,
            "V20": -0.0690831352230203,
            "V21": -0.225775248033138,
            "V22": -0.638671952771851,
            "V23": 0.101288021253234,
            "V24": -0.339846475529127,
            "V25": 0.167170404418143,
            "V26": 0.125894532368176,
            "V27": -0.00898309914322813,
            "V28": 0.0147241691924927,
            "Amount": 2.69,
        },
        {
            "Time": 1.0,
            "V1": -1.358354061597,
            "V2": -1.34016307473609,
            "V3": 1.77320934263119,
            "V4": 0.379779593034341,
            "V5": -0.503198133318193,
            "V6": 1.80049938079263,
            "V7": 0.791460956450422,
            "V8": 0.247675786588991,
            "V9": -1.51465432260541,
            "V10": 0.207642865198444,
            "V11": 0.624501459424895,
            "V12": 0.0660836853278602,
            "V13": 0.717292731410831,
            "V14": -0.165945922068187,
            "V15": 2.34586494901581,
            "V16": -2.8900831942453,
            "V17": 1.10996937869599,
            "V18": -0.121359313195888,
            "V19": -2.26185709530414,
            "V20": 0.524979725299647,
            "V21": 0.247998153469754,
            "V22": 0.771679401917229,
            "V23": 0.909412262347719,
            "V24": -0.689280956490685,
            "V25": -0.327641834931714,
            "V26": -0.139096571514147,
            "V27": -0.0553535518710523,
            "V28": -0.0597518405929204,
            "Amount": 378.66,
        },
        {
            "Time": 1.0,
            "V1": -0.966271711572087,
            "V2": -0.185226008082898,
            "V3": 1.79299333957872,
            "V4": -0.863291275036446,
            "V5": -0.0103088796030823,
            "V6": 1.24720316756428,
            "V7": 0.23760893977178,
            "V8": 0.377435874652568,
            "V9": -1.38702406266235,
            "V10": -0.0549519222890536,
            "V11": -0.226487263835401,
            "V12": 0.178228225877303,
            "V13": 0.507756869957169,
            "V14": -0.28792374549456,
            "V15": -0.631418117709045,
            "V16": -1.0596472454325,
            "V17": -0.684092786345479,
            "V18": 1.96577500349538,
            "V19": -1.23262574579631,
            "V20": -0.208037781160366,
            "V21": -0.108300452035545,
            "V22": 0.00527359678253453,
            "V23": -0.190320518742841,
            "V24": -1.17557533186321,
            "V25": 0.647376034602038,
            "V26": -0.221928844458407,
            "V27": 0.0627228487293033,
            "V28": 0.0614576285006353,
            "Amount": 123.50,
        },
        {
            "Time": 2.0,
            "V1": -1.15823309349523,
            "V2": 0.877736754848451,
            "V3": 1.548717846511,
            "V4": 0.403033933955121,
            "V5": -0.407193377311653,
            "V6": 0.0959214624684256,
            "V7": 0.592940745385545,
            "V8": -0.270532677192282,
            "V9": 0.817739308235294,
            "V10": 0.753074431976354,
            "V11": -0.822842877946363,
            "V12": 0.53819555014995,
            "V13": 1.3458515932154,
            "V14": -1.11966983471731,
            "V15": 0.175121130008994,
            "V16": -0.451449182813529,
            "V17": -0.237033239362776,
            "V18": -0.0381947870354265,
            "V19": 0.803486924960175,
            "V20": 0.408542360392758,
            "V21": -0.00943069713232919,
            "V22": 0.79827849458971,
            "V23": -0.137458079619063,
            "V24": 0.141266983824769,
            "V25": -0.206009587619756,
            "V26": 0.502292224181569,
            "V27": 0.219422229513064,
            "V28": 0.215153147499206,
            "Amount": 69.99,
        },
    ]

    df = pd.DataFrame(samples, columns=feature_columns)
    return df


def main():
    scaler, model = load_artifacts()

    sample_df = build_sample_dataframe()
    feature_columns = sample_df.columns.tolist()

    scaled_features = scaler.transform(sample_df[feature_columns])

    anomaly_scores = model.decision_function(scaled_features)
    predicted_classes = model.predict(scaled_features)

    print("Example predictions on inlined sample data:")
    for index, (score, pred) in enumerate(zip(anomaly_scores, predicted_classes), start=1):
        print(f"Transaction {index}: fraud_score={score:.4f}, predicted_class={int(pred)}")

    # =============================
    # Kaggle-derived sample (5 rows)
    # =============================
    print("\nLoading 5 rows directly from the Kaggle dataset (4 normal + 1 fraud)...")
    kaggle_path = kagglehub.dataset_download("whenamancodes/fraud-detection")
    csv_files = [f for f in os.listdir(kaggle_path) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError("No CSV file found in downloaded dataset path.")
    df_full = pd.read_csv(os.path.join(kaggle_path, csv_files[0]))

    target_col = 'Class' if 'Class' in df_full.columns else 'isFraud'
    feature_columns_kaggle = [c for c in df_full.columns if c != target_col]

    normal_rows = df_full[df_full[target_col] == 0].head(4)
    fraud_rows = df_full[df_full[target_col] == 1].head(1)
    df_5 = pd.concat([normal_rows, fraud_rows], ignore_index=True)

    X_kaggle = df_5[feature_columns_kaggle]
    y_true = df_5[target_col].to_numpy()

    X_kaggle_scaled = scaler.transform(X_kaggle[feature_columns_kaggle])
    kaggle_scores = model.decision_function(X_kaggle_scaled)
    kaggle_preds = model.predict(X_kaggle_scaled)

    print(f"Model threshold: {getattr(model, 'threshold_', 'unset')}")
    print("Predictions on Kaggle-derived rows:")
    for idx, (score, pred, true_label) in enumerate(zip(kaggle_scores, kaggle_preds, y_true), start=1):
        print(f"Kaggle row {idx}: fraud_score={score:.4f}, predicted_class={int(pred)}, true_class={int(true_label)}")

    # =============================
    # Kaggle 100-row evaluation
    # =============================
    print("\nLoading 100 rows from Kaggle dataset (≈95 normal + 5 fraud if available)...")
    # ensure we pull new slices to avoid overlap with the first 5
    normal_100 = df_full[df_full[target_col] == 0].head(95)
    fraud_100 = df_full[df_full[target_col] == 1].head(5)
    df_100 = pd.concat([normal_100, fraud_100], ignore_index=True)

    X_100 = df_100[feature_columns_kaggle]
    y_100 = df_100[target_col].to_numpy()
    X_100_scaled = scaler.transform(X_100[feature_columns_kaggle])
    scores_100 = model.decision_function(X_100_scaled)
    preds_100 = model.predict(X_100_scaled)

    # Simple metrics
    from sklearn.metrics import classification_report, confusion_matrix, average_precision_score, roc_auc_score
    print("\n=== 100-row Evaluation ===")
    print("Confusion Matrix:\n", confusion_matrix(y_100, preds_100))
    print(classification_report(y_100, preds_100, digits=4))
    try:
        print("ROC AUC:", roc_auc_score(y_100, scores_100))
        print("Average Precision:", average_precision_score(y_100, scores_100))
    except Exception:
        pass

    # =============================
    # Threshold override experiment
    # =============================
    override_threshold = 6.0  # try lower than model threshold (~12)
    preds_override = (scores_100 > override_threshold).astype(int)

    from sklearn.metrics import classification_report, confusion_matrix
    print("\n=== 100-row Evaluation (Override Threshold) ===")
    print(f"Override threshold: {override_threshold}")
    print("Confusion (override):\n", confusion_matrix(y_100, preds_override))
    print(classification_report(y_100, preds_override, digits=4))


if __name__ == "__main__":
    main()


