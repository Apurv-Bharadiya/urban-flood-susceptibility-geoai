"""Leakage-free Spatial Block Cross-Validation & VIF Screening Pipeline.

Demonstrates best-practice geospatial machine learning for urban flood susceptibility:
1. Variance Inflation Factor (VIF) multicollinearity screening (threshold: VIF < 10)
2. 5-fold 2 km x 2 km Spatial Block Cross-Validation (GroupKFold)
3. Model benchmarking (Random Forest vs. XGBoost) vs. naive random StratifiedKFold
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from xgboost import XGBClassifier

from generate_demo_data import generate_synthetic_urban_flood_dataset

DATA_PATH = Path("data/demo_urban_flood_samples.csv")
OUTPUT_DIR = Path("outputs")
BLOCK_SIZE_M = 2000
N_SPLITS = 5
VIF_THRESHOLD = 10.0


def compute_vif(df_features: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor for each predictor column."""
    vif_rows = []
    cols = list(df_features.columns)
    for col in cols:
        others = [c for c in cols if c != col]
        reg = LinearRegression().fit(df_features[others], df_features[col])
        r2 = reg.score(df_features[others], df_features[col])
        vif = np.inf if r2 >= 0.9999 else 1.0 / (1.0 - r2)
        vif_rows.append({"feature": col, "vif": round(float(vif), 3), "pass_lt_10": vif < VIF_THRESHOLD})
    return pd.DataFrame(vif_rows).sort_values("vif", ascending=False).reset_index(drop=True)


def assign_spatial_blocks(df: pd.DataFrame, block_size_m: int = BLOCK_SIZE_M) -> np.ndarray:
    """Assign each sample to a discrete 2D spatial grid block."""
    bx = (df["x_m"] // block_size_m).astype(int)
    by = (df["y_m"] // block_size_m).astype(int)
    return (bx.astype(str) + "_" + by.astype(str)).to_numpy()


def evaluate_cv(model, X: pd.DataFrame, y: pd.Series, splitter, groups=None) -> dict:
    aucs, accs, f1s = [], [], []
    split_iter = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for train_idx, test_idx in split_iter:
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        probs = model.predict_proba(X.iloc[test_idx])[:, 1]
        preds = (probs >= 0.5).astype(int)
        aucs.append(roc_auc_score(y.iloc[test_idx], probs))
        accs.append(accuracy_score(y.iloc[test_idx], preds))
        f1s.append(f1_score(y.iloc[test_idx], preds))
    return {
        "roc_auc": round(float(np.mean(aucs)), 4),
        "accuracy": round(float(np.mean(accs)), 4),
        "f1_score": round(float(np.mean(f1s)), 4),
    }


def main():
    df = pd.read_csv(DATA_PATH) if DATA_PATH.exists() else generate_synthetic_urban_flood_dataset(output_path=DATA_PATH)
    feature_cols = [c for c in df.columns if c not in {"x_m", "y_m", "flood_label"}]
    X, y = df[feature_cols], df["flood_label"]

    print("\n--- 1. VIF Multicollinearity Screening ---")
    vif_df = compute_vif(X)
    print(vif_df.to_string(index=False))

    selected_features = vif_df.loc[vif_df["pass_lt_10"], "feature"].tolist()
    X_clean = X[selected_features]
    groups = assign_spatial_blocks(df, BLOCK_SIZE_M)

    models = {
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    records = []
    spatial_cv = GroupKFold(n_splits=N_SPLITS)
    random_cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    for name, clf in models.items():
        sp_metrics = evaluate_cv(clf, X_clean, y, spatial_cv, groups=groups)
        records.append({"model": name, "validation": f"{N_SPLITS}-Fold {BLOCK_SIZE_M // 1000}km Spatial Block CV", **sp_metrics})

        rd_metrics = evaluate_cv(clf, X_clean, y, random_cv)
        records.append({"model": name, "validation": f"{N_SPLITS}-Fold Random Stratified CV", **rd_metrics})

    results_df = pd.DataFrame(records)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(OUTPUT_DIR / "benchmark_metrics.csv", index=False)
    vif_df.to_csv(OUTPUT_DIR / "vif_screening.csv", index=False)

    print("\n--- 2. Model Benchmark Summary ---")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
