"""
NEXORA — Interactive Machine Learning Studio (MATH 461, CASPAM, BZU Multan)
Student: Kaifa Shareef (BSM-23-26) | Instructor: Prof. Dr. Imran Javaid

Random Forest Training Workflow for PND FMCG Stockout Risk Prediction.
DATA INTEGRITY NOTICE: Runs on synthetic demonstration data (data/synthetic-demo-data.csv)
until authorized Pak National Distributors (PND) ERP records are supplied.
"""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    inv_pos = out["current_stock"] + out["in_transit_stock"]
    out["days_cover"] = inv_pos / out["avg_daily_demand"].clip(lower=1.0)
    out["demand_cv"] = out["demand_std"] / out["avg_daily_demand"].clip(lower=1.0)
    out["inv_pos_ratio"] = inv_pos / (out["avg_daily_demand"] * out["lead_time_days"]).clip(lower=1.0)
    return out


def main() -> None:
    df = pd.read_csv("data/synthetic-demo-data.csv")
    df = engineer_features(df)

    feature_cols = [
        "days_cover",
        "demand_cv",
        "lead_time_days",
        "supplier_reliability",
        "promotion_active",
        "seasonal_index",
        "recent_sales_trend",
        "inv_pos_ratio",
    ]
    X = df[feature_cols]
    y = df["stockout_risk_label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=461
    )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        max_features="sqrt",
        class_weight="balanced",
        oob_score=True,
        random_state=461,
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    print("=== NEXORA PND DEMONSTRATION RANDOM FOREST EVALUATION ===")
    print(f"OOB Accuracy: {rf.oob_score_:.4f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_prob):.4f}")
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=461)
    cv_f1 = cross_val_score(rf, X, y, cv=cv, scoring="f1")
    print(f"5-Fold Stratified CV F1: {cv_f1.mean():.4f} +/- {cv_f1.std():.4f}")


if __name__ == "__main__":
    main()
