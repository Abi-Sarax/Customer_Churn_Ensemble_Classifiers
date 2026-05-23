"""
Ultra-Minimal Publication Analysis
===================================
Very fast - no retrieval features, just quick ML metrics
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score, recall_score, precision_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Constants
DATA_PATH = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TARGET_COLUMN = "Churn"
DROP_COLUMNS = ["customerID"]
RANDOM_STATE = 42

# Numeric and categorical columns
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
                    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
                    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
                    "Contract", "PaperlessBilling", "PaymentMethod"]


def load_and_preprocess():
    """Load and basic preprocess."""
    df = pd.read_csv(DATA_PATH)
    df = df.drop(columns=DROP_COLUMNS)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"Yes": 1, "No": 0})
    
    x = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return x, y


def build_preprocessor():
    """Build simple preprocessor."""
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), NUMERIC_COLS),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), CATEGORICAL_COLS)
        ]
    )


def evaluate(y_true, y_pred, y_prob):
    """Compute metrics."""
    return {
        "f1": f1_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob)
    }


def run_cv(model_fn, n_splits=5):
    """Run cross-validation."""
    x, y = load_and_preprocess()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    
    all_metrics = []
    
    for fold, (tr_idx, te_idx) in enumerate(skf.split(x, y)):
        x_tr, x_te = x.iloc[tr_idx], x.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        
        preprocessor = build_preprocessor()
        X_tr = preprocessor.fit_transform(x_tr)
        X_te = preprocessor.transform(x_te)
        
        model = model_fn()
        model.fit(X_tr, y_tr)
        
        probs = model.predict_proba(X_te)[:, 1]
        
        # Find best threshold
        best_f1, best_th = 0, 0.5
        for th in np.arange(0.2, 0.8, 0.05):
            preds = (probs >= th).astype(int)
            f1 = f1_score(y_te, preds)
            if f1 > best_f1:
                best_f1, best_th = f1, th
        
        preds = (probs >= best_th).astype(int)
        m = evaluate(y_te, preds, probs)
        m["threshold"] = best_th
        all_metrics.append(m)
        
        print(f"Fold {fold+1}: F1={m['f1']:.4f}, Recall={m['recall']:.4f}, AUC={m['roc_auc']:.4f}")
    
    return all_metrics


def print_summary(metrics, name):
    """Print summary with CI."""
    print(f"\n{name}")
    print("-" * 40)
    
    for key in ["f1", "recall", "precision", "roc_auc"]:
        values = [m[key] for m in metrics]
        mean, std = np.mean(values), np.std(values)
        se = std / np.sqrt(len(values))
        ci = stats.t.ppf(0.975, len(values)-1) * se
        print(f"  {key.upper()}: {mean:.4f} ± {std:.4f}  [{mean-ci:.4f}, {mean+ci:.4f}]")


def ablation_study():
    """Ablation: Base vs Enhanced."""
    print("\n" + "=" * 50)
    print("ABLATION STUDY")
    print("=" * 50)
    
    # Base: Simple LR
    print("\n[1] Base Logistic Regression:")
    base_metrics = run_cv(lambda: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE))
    print_summary(base_metrics, "Base LR Results")
    
    # Enhanced: LR with more regularization tuning
    print("\n[2] Tuned Logistic Regression (C=0.5):")
    tuned_metrics = run_cv(lambda: LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=RANDOM_STATE))
    print_summary(tuned_metrics, "Tuned LR Results")
    
    # Random Forest
    print("\n[3] Random Forest:")
    rf_metrics = run_cv(lambda: RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE))
    print_summary(rf_metrics, "RF Results")
    
    return {
        "base_lr": base_metrics,
        "tuned_lr": tuned_metrics,
        "rf": rf_metrics
    }


def hyperparameter_sensitivity():
    """Test different hyperparameters."""
    print("\n" + "=" * 50)
    print("HYPERPARAMETER SENSITIVITY")
    print("=" * 50)
    
    x, y = load_and_preprocess()
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(x)
    
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    
    results = []
    for C in [0.01, 0.1, 0.5, 1.0, 2.0]:
        f1s = []
        for tr_idx, te_idx in skf.split(X, y):
            X_tr, X_te = X[tr_idx], X[te_idx]
            y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
            
            model = LogisticRegression(max_iter=1000, class_weight="balanced", C=C, random_state=RANDOM_STATE)
            model.fit(X_tr, y_tr)
            probs = model.predict_proba(X_te)[:, 1]
            
            best_f1 = 0
            for th in np.arange(0.2, 0.8, 0.05):
                f1 = f1_score(y_te, (probs >= th).astype(int))
                if f1 > best_f1:
                    best_f1 = f1
            f1s.append(best_f1)
        
        mean_f1 = np.mean(f1s)
        print(f"C={C}: F1={mean_f1:.4f} ± {np.std(f1s):.4f}")
        results.append({"C": C, "f1": mean_f1, "std": np.std(f1s)})
    
    return results


def statistical_test():
    """Paired t-test between models."""
    print("\n" + "=" * 50)
    print("STATISTICAL SIGNIFICANCE")
    print("=" * 50)
    
    x, y = load_and_preprocess()
    preprocessor = build_preprocessor()
    X = preprocessor.fit_transform(x)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    
    lr_f1s, rf_f1s = [], []
    
    for tr_idx, te_idx in skf.split(X, y):
        X_tr, X_te = X[tr_idx], X[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]
        
        # LR
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)
        lr.fit(X_tr, y_tr)
        probs = lr.predict_proba(X_te)[:, 1]
        best_f1 = max(f1_score(y_te, (probs >= th).astype(int)) for th in np.arange(0.2, 0.8, 0.05))
        lr_f1s.append(best_f1)
        
        # RF
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=RANDOM_STATE)
        rf.fit(X_tr, y_tr)
        probs = rf.predict_proba(X_te)[:, 1]
        best_f1 = max(f1_score(y_te, (probs >= th).astype(int)) for th in np.arange(0.2, 0.8, 0.05))
        rf_f1s.append(best_f1)
    
    t_stat, p_value = stats.ttest_rel(lr_f1s, rf_f1s)
    print(f"LR F1: {np.mean(lr_f1s):.4f} ± {np.std(lr_f1s):.4f}")
    print(f"RF F1: {np.mean(rf_f1s):.4f} ± {np.std(rf_f1s):.4f}")
    print(f"Paired t-test: t={t_stat:.4f}, p={p_value:.4f}")
    print(f"Significant at α=0.05: {'Yes' if p_value < 0.05 else 'No'}")
    
    return {"t_stat": t_stat, "p_value": p_value}


if __name__ == "__main__":
    print("\n" + "#" * 50)
    print("# PUBLICATION ANALYSIS (FAST VERSION)")
    print("#" * 50)
    
    ablation_results = ablation_study()
    sensitivity_results = hyperparameter_sensitivity()
    stats_results = statistical_test()
    
    print("\n" + "#" * 50)
    print("# ANALYSIS COMPLETE")
    print("#" * 50)