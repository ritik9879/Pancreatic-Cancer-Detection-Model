import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from plots import (
    save_confusion_matrix,
    save_roc_curve,
    save_feature_importance,
    save_class_distribution,
)

TARGET_COL = "Survival_Status"

def build_preprocess(df: pd.DataFrame):
    cat_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    num_cols = [c for c in df.columns if c not in cat_cols + [TARGET_COL]]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, num_cols),
            ("cat", categorical_pipe, cat_cols),
        ],
        remainder="drop",
    )
    return pre, num_cols, cat_cols

def main():
    parser = argparse.ArgumentParser(description="Train pancreatic cancer survival models.")
    parser.add_argument("--data", type=str, default="data/sample_pancreatic_dataset.csv", help="Path to CSV dataset")
    parser.add_argument("--outdir", type=str, default="results", help="Output directory for results")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test split size")
    parser.add_argument("--random_state", type=int, default=42, help="Random state")
    args = parser.parse_args()

    data_path = Path(args.data)
    outdir = Path(args.outdir)
    figdir = outdir / "figures"
    modeldir = outdir / "models"
    for d in [outdir, figdir, modeldir]:
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {list(df.columns)}")

    # Basic target cleaning
    y = df[TARGET_COL].astype(int).values
    X = df.drop(columns=[TARGET_COL])

    pre, num_cols, cat_cols = build_preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )

    # Models
    rf = RandomForestClassifier(
        n_estimators=300, random_state=args.random_state, n_jobs=-1, class_weight="balanced"
    )
    lr = LogisticRegression(max_iter=2000, class_weight="balanced")

    rf_pipe = Pipeline(steps=[("preprocess", pre), ("model", rf)])
    lr_pipe = Pipeline(steps=[("preprocess", pre), ("model", lr)])

    # Train
    rf_pipe.fit(X_train, y_train)
    lr_pipe.fit(X_train, y_train)

    # Predict
    rf_pred = rf_pipe.predict(X_test)
    lr_pred = lr_pipe.predict(X_test)

    rf_proba = rf_pipe.predict_proba(X_test)[:, 1]
    lr_proba = lr_pipe.predict_proba(X_test)[:, 1]

    # Metrics
    rf_acc = float(accuracy_score(y_test, rf_pred))
    lr_acc = float(accuracy_score(y_test, lr_pred))

    metrics = {
        "dataset": str(data_path),
        "n_records": int(len(df)),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "random_forest": {
            "accuracy": rf_acc,
            "classification_report": classification_report(y_test, rf_pred, output_dict=True),
        },
        "logistic_regression": {
            "accuracy": lr_acc,
            "classification_report": classification_report(y_test, lr_pred, output_dict=True),
        },
    }

    # Save metrics
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Save text reports
    (outdir / "rf_classification_report.txt").write_text(classification_report(y_test, rf_pred))
    (outdir / "lr_classification_report.txt").write_text(classification_report(y_test, lr_pred))

    # Plots
    save_class_distribution(y, figdir / "class_distribution.png")
    save_confusion_matrix(y_test, rf_pred, figdir / "confusion_matrix_rf.png", title="Confusion Matrix (Random Forest)")
    save_confusion_matrix(y_test, lr_pred, figdir / "confusion_matrix_lr.png", title="Confusion Matrix (Logistic Regression)")
    rf_auc = save_roc_curve(y_test, rf_proba, figdir / "roc_curve_rf.png", title="ROC Curve (Random Forest)")
    lr_auc = save_roc_curve(y_test, lr_proba, figdir / "roc_curve_lr.png", title="ROC Curve (Logistic Regression)")
    metrics["random_forest"]["auc"] = float(rf_auc)
    metrics["logistic_regression"]["auc"] = float(lr_auc)
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Feature names for RF importance (after one-hot)
    pre_fitted = rf_pipe.named_steps["preprocess"]
    ohe = pre_fitted.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = ohe.get_feature_names_out(cat_cols).tolist() if len(cat_cols) else []
    feature_names = num_cols + cat_feature_names
    importances = rf_pipe.named_steps["model"].feature_importances_
    save_feature_importance(feature_names, importances, figdir / "feature_importance_rf.png")

    # Save models
    joblib.dump(rf_pipe, modeldir / "random_forest_pipeline.joblib")
    joblib.dump(lr_pipe, modeldir / "logistic_regression_pipeline.joblib")

    print("✅ Done!")
    print(f"Random Forest Accuracy: {rf_acc:.4f} | AUC: {rf_auc:.4f}")
    print(f"Logistic Regression Accuracy: {lr_acc:.4f} | AUC: {lr_auc:.4f}")
    print(f"Outputs saved to: {outdir.resolve()}")

if __name__ == "__main__":
    main()
