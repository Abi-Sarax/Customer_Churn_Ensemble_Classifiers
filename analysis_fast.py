"""
Fast Publication Analysis Module
=================================
Simplified version for quick results
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.utils import resample

from ml_pipeline import (
    DATA_PATH,
    TARGET_COLUMN,
    DROP_COLUMNS,
    RANDOM_STATE,
    HybridFeatureSelector,
    RetrievalFeatureAugmenter,
    build_preprocessor,
    evaluate_at_threshold,
    choose_threshold,
)


def balance_data(x_train, y_train):
    """Balance training data."""
    train_df = x_train.copy()
    train_df[TARGET_COLUMN] = y_train.values
    majority = train_df[train_df[TARGET_COLUMN] == 0]
    minority = train_df[train_df[TARGET_COLUMN] == 1]
    minority_upsampled = resample(minority, replace=True, n_samples=len(majority), random_state=RANDOM_STATE)
    balanced = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=RANDOM_STATE)
    return balanced.drop(columns=[TARGET_COLUMN]), balanced[TARGET_COLUMN]


def quick_ablation(df, n_splits=3):
    """Quick ablation study with fewer folds."""
    print("\n" + "=" * 60)
    print("ABLATION STUDY (3-Fold)")
    print("=" * 60)
    
    raw_x = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    results = []
    
    # Config 1: Base LR
    print("\n[1/3] Base Logistic Regression...")
    fold_scores = []
    for train_idx, test_idx in skf.split(raw_x, y):
        x_train, x_test = raw_x.iloc[train_idx], raw_x.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        x_train_b, y_train_b = balance_data(x_train, y_train)
        
        preprocessor = build_preprocessor(x_train)
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
        ])
        model.fit(x_train_b, y_train_b)
        probs = model.predict_proba(x_test)[:, 1]
        _, metrics = choose_threshold(y_test, probs)
        fold_scores.append(metrics["f1"])
    
    f1_mean, f1_std = np.mean(fold_scores), np.std(fold_scores)
    print(f"  F1: {f1_mean:.4f} ± {f1_std:.4f}")
    results.append({"config": "Base LR", "f1": f1_mean, "f1_std": f1_std})
    
    # Config 2: Stacking (no retrieval)
    print("\n[2/3] Stacked Ensemble (no retrieval)...")
    fold_scores = []
    for train_idx, test_idx in skf.split(raw_x, y):
        x_train, x_test = raw_x.iloc[train_idx], raw_x.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        x_train_b, y_train_b = balance_data(x_train, y_train)
        
        preprocessor = build_preprocessor(x_train)
        estimators = [
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("selector", HybridFeatureSelector()),
            ("clf", StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000), cv=3, n_jobs=1))
        ])
        model.fit(x_train_b, y_train_b)
        probs = model.predict_proba(x_test)[:, 1]
        _, metrics = choose_threshold(y_test, probs)
        fold_scores.append(metrics["f1"])
    
    f1_mean, f1_std = np.mean(fold_scores), np.std(fold_scores)
    print(f"  F1: {f1_mean:.4f} ± {f1_std:.4f}")
    results.append({"config": "Stacked Ensemble", "f1": f1_mean, "f1_std": f1_std})
    
    # Config 3: Full model with retrieval
    print("\n[3/3] Retrieval-Augmented Stacked Ensemble...")
    fold_scores = []
    for train_idx, test_idx in skf.split(raw_x, y):
        x_train_raw, x_test_raw = raw_x.iloc[train_idx].copy(), raw_x.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        retriever = RetrievalFeatureAugmenter(n_neighbors=25)
        x_train = retriever.fit_transform_training(x_train_raw, y_train)
        x_test = retriever.transform(x_test_raw)
        
        preprocessor = build_preprocessor(x_train)
        estimators = [
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("selector", HybridFeatureSelector(mi_top_k=30, rf_top_k=30, min_features=18)),
            ("clf", StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000), cv=3, passthrough=True, n_jobs=1))
        ])
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_test)[:, 1]
        _, metrics = choose_threshold(y_test, probs)
        fold_scores.append(metrics["f1"])
    
    f1_mean, f1_std = np.mean(fold_scores), np.std(fold_scores)
    print(f"  F1: {f1_mean:.4f} ± {f1_std:.4f}")
    results.append({"config": "Retrieval-Augmented Stacked", "f1": f1_mean, "f1_std": f1_std})
    
    return results


def quick_cv(df, n_splits=5):
    """Quick cross-validation for full model."""
    print("\n" + "=" * 60)
    print(f"K-FOLD CROSS-VALIDATION ({n_splits}-Fold)")
    print("=" * 60)
    
    raw_x = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    metrics_accum = {"accuracy": [], "precision": [], "recall": [], "f1": [], "roc_auc": []}
    
    for fold, (train_idx, test_idx) in enumerate(skf.split(raw_x, y)):
        print(f"Fold {fold+1}/{n_splits}...", end=" ")
        
        x_train_raw, x_test_raw = raw_x.iloc[train_idx].copy(), raw_x.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        
        retriever = RetrievalFeatureAugmenter(n_neighbors=25)
        x_train = retriever.fit_transform_training(x_train_raw, y_train)
        x_test = retriever.transform(x_test_raw)
        
        preprocessor = build_preprocessor(x_train)
        estimators = [
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("selector", HybridFeatureSelector(mi_top_k=30, rf_top_k=30, min_features=18)),
            ("clf", StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000), cv=3, passthrough=True, n_jobs=1))
        ])
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_test)[:, 1]
        _, m = choose_threshold(y_test, probs)
        
        for k in metrics_accum:
            metrics_accum[k].append(m[k])
        print(f"F1={m['f1']:.4f}, Recall={m['recall']:.4f}")
    
    print("\n" + "-" * 40)
    print("CV Summary:")
    for k, v in metrics_accum.items():
        mean, std = np.mean(v), np.std(v)
        se = std / np.sqrt(n_splits)
        ci = stats.t.ppf(0.975, n_splits-1) * se
        print(f"  {k.upper()}: {mean:.4f} ± {std:.4f}  [95% CI: {mean-ci:.4f}, {mean+ci:.4f}]")
    
    return {k: {"mean": np.mean(v), "std": np.std(v), "ci_lower": np.mean(v) - stats.t.ppf(0.975, n_splits-1)*se, "ci_upper": np.mean(v) + stats.t.ppf(0.975, n_splits-1)*se} for k, v in metrics_accum.items()}


def sensitivity_analysis(df):
    """Quick sensitivity analysis for n_neighbors."""
    print("\n" + "=" * 60)
    print("HYPERPARAMETER SENSITIVITY (n_neighbors)")
    print("=" * 60)
    
    raw_x = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    
    # Use single train/test split for speed
    from sklearn.model_selection import train_test_split
    x_train_raw, x_test_raw, y_train, y_test = train_test_split(raw_x, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    
    results = []
    for n_neighbors in [10, 15, 20, 25, 30]:
        print(f"\nn_neighbors = {n_neighbors}...", end=" ")
        
        retriever = RetrievalFeatureAugmenter(n_neighbors=n_neighbors)
        x_train = retriever.fit_transform_training(x_train_raw, y_train)
        x_test = retriever.transform(x_test_raw)
        
        preprocessor = build_preprocessor(x_train)
        estimators = [
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ("rf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced", n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=100, random_state=RANDOM_STATE)),
        ]
        model = Pipeline([
            ("preprocessor", preprocessor),
            ("selector", HybridFeatureSelector(mi_top_k=30, rf_top_k=30, min_features=18)),
            ("clf", StackingClassifier(estimators=estimators, final_estimator=LogisticRegression(max_iter=1000), cv=3, passthrough=True, n_jobs=1))
        ])
        model.fit(x_train, y_train)
        probs = model.predict_proba(x_test)[:, 1]
        _, m = choose_threshold(y_test, probs)
        
        print(f"F1={m['f1']:.4f}, ROC-AUC={m['roc_auc']:.4f}")
        results.append({"n_neighbors": n_neighbors, **m})
    
    best = max(results, key=lambda x: x["f1"])
    print(f"\nBest: n_neighbors = {best['n_neighbors']} (F1 = {best['f1']:.4f})")
    
    return results


def main():
    print("\n" + "#" * 60)
    print("# PUBLICATION ANALYSIS - Quick Version")
    print("#" * 60)
    
    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    print(f"Dataset: {len(df)} samples, {df[TARGET_COLUMN].mean()*100:.1f}% churn rate")
    
    # 1. Ablation Study
    ablation = quick_ablation(df, n_splits=3)
    
    # 2. Cross-Validation
    cv = quick_cv(df, n_splits=5)
    
    # 3. Sensitivity
    sensitivity = sensitivity_analysis(df)
    
    print("\n" + "#" * 60)
    print("# ANALYSIS COMPLETE")
    print("#" * 60)
    
    return ablation, cv, sensitivity


if __name__ == "__main__":
    main()