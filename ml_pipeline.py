from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample


RANDOM_STATE = 42
TARGET_COLUMN = "Churn"
DROP_COLUMNS = ["customerID"]
DATA_PATH = Path("WA_Fn-UseC_-Telco-Customer-Churn.csv")
ARTIFACT_PATH = Path("artifacts/churn_bundle.joblib")
RETRIEVAL_NEIGHBORS = 25
RETRIEVAL_NUMERIC_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
RETRIEVAL_CATEGORICAL_COLUMNS = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]


class HybridFeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, mi_top_k: int = 25, rf_top_k: int = 25, min_features: int = 15):
        self.mi_top_k = mi_top_k
        self.rf_top_k = rf_top_k
        self.min_features = min_features

    def fit(self, X: Any, y: Any) -> "HybridFeatureSelector":
        dense_x = X.toarray() if sparse.issparse(X) else np.asarray(X)
        n_features = dense_x.shape[1]

        mi_scores = mutual_info_classif(dense_x, y, random_state=RANDOM_STATE)
        rf_model = RandomForestClassifier(
            n_estimators=250,
            random_state=RANDOM_STATE,
            class_weight="balanced",
            n_jobs=1,
        )
        rf_model.fit(dense_x, y)
        rf_scores = rf_model.feature_importances_

        mi_indices = np.argsort(mi_scores)[::-1][: min(self.mi_top_k, n_features)]
        rf_indices = np.argsort(rf_scores)[::-1][: min(self.rf_top_k, n_features)]
        selected = sorted(set(mi_indices).union(rf_indices))

        if len(selected) < min(self.min_features, n_features):
            blended_scores = mi_scores + rf_scores
            fallback = np.argsort(blended_scores)[::-1][: min(self.min_features, n_features)]
            selected = sorted(set(selected).union(fallback))

        self.support_mask_ = np.zeros(n_features, dtype=bool)
        self.support_mask_[selected] = True
        self.mi_scores_ = mi_scores
        self.rf_scores_ = rf_scores
        return self

    def transform(self, X: Any) -> Any:
        return X[:, self.support_mask_]

    def get_support(self) -> np.ndarray:
        return self.support_mask_


class RetrievalFeatureAugmenter:
    def __init__(self, n_neighbors: int = RETRIEVAL_NEIGHBORS):
        self.n_neighbors = n_neighbors
        self.numeric_columns = RETRIEVAL_NUMERIC_COLUMNS
        self.categorical_columns = RETRIEVAL_CATEGORICAL_COLUMNS

    def fit(self, x: pd.DataFrame, y: pd.Series) -> "RetrievalFeatureAugmenter":
        self.reference_x_ = x.copy()
        self.reference_y_ = pd.Series(y.values, index=x.index, name=TARGET_COLUMN)
        self.encoder_ = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    self.numeric_columns,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    self.categorical_columns,
                ),
            ]
        )
        encoded_reference = self.encoder_.fit_transform(self.reference_x_)
        self.reference_matrix_ = encoded_reference.toarray() if sparse.issparse(encoded_reference) else np.asarray(encoded_reference)
        self.nn_model_ = NearestNeighbors(
            n_neighbors=min(self.n_neighbors + 1, len(self.reference_x_)),
            metric="euclidean",
        )
        self.nn_model_.fit(self.reference_matrix_)
        return self

    def _majority_value(self, series: pd.Series) -> str:
        mode = series.mode(dropna=True)
        if mode.empty:
            return "Unknown"
        return str(mode.iloc[0])

    def _build_row_features(self, query_row: pd.Series, neighbor_rows: pd.DataFrame, neighbor_targets: pd.Series) -> dict[str, Any]:
        safe_total = pd.to_numeric(neighbor_rows["TotalCharges"], errors="coerce")
        features = {
            "neighbor_churn_rate": round(float(neighbor_targets.mean()), 4),
            "neighbor_avg_tenure": round(float(neighbor_rows["tenure"].mean()), 2),
            "neighbor_avg_monthly_charges": round(float(neighbor_rows["MonthlyCharges"].mean()), 2),
            "neighbor_avg_total_charges": round(float(safe_total.mean()), 2),
            "neighbor_majority_contract": self._majority_value(neighbor_rows["Contract"]),
            "neighbor_majority_internet": self._majority_value(neighbor_rows["InternetService"]),
            "neighbor_majority_payment": self._majority_value(neighbor_rows["PaymentMethod"]),
            "neighbor_contract_match_ratio": round(float((neighbor_rows["Contract"] == query_row["Contract"]).mean()), 4),
            "neighbor_payment_match_ratio": round(float((neighbor_rows["PaymentMethod"] == query_row["PaymentMethod"]).mean()), 4),
        }
        return features

    def _resolve_neighbors(self, query_index: Any, neighbor_indices: np.ndarray, exclude_self: bool) -> np.ndarray:
        resolved = neighbor_indices.tolist()
        if exclude_self and query_index in self.reference_x_.index:
            resolved = [idx for idx in resolved if self.reference_x_.index[idx] != query_index]
        if not resolved:
            resolved = neighbor_indices.tolist()
        return np.array(resolved[: self.n_neighbors], dtype=int)

    def transform(self, x: pd.DataFrame, exclude_self: bool = False) -> pd.DataFrame:
        encoded_query = self.encoder_.transform(x)
        query_matrix = encoded_query.toarray() if sparse.issparse(encoded_query) else np.asarray(encoded_query)
        _, all_neighbor_indices = self.nn_model_.kneighbors(query_matrix)

        retrieval_rows: list[dict[str, Any]] = []
        for row_number, query_index in enumerate(x.index):
            resolved_indices = self._resolve_neighbors(query_index, all_neighbor_indices[row_number], exclude_self=exclude_self)
            neighbor_rows = self.reference_x_.iloc[resolved_indices]
            neighbor_targets = self.reference_y_.iloc[resolved_indices]
            retrieval_rows.append(self._build_row_features(x.iloc[row_number], neighbor_rows, neighbor_targets))

        retrieval_df = pd.DataFrame(retrieval_rows, index=x.index)
        return pd.concat([x.copy(), retrieval_df], axis=1)

    def fit_transform_training(self, x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        self.fit(x, y)
        return self.transform(x, exclude_self=True)


@dataclass
class TrainingArtifacts:
    model: Pipeline
    retrieval_augmenter: RetrievalFeatureAugmenter
    metrics: dict[str, float]
    input_schema: list[dict[str, Any]]
    selected_feature_names: list[str]
    feature_importance: list[dict[str, float]]
    raw_feature_importance: list[dict[str, float]]
    feature_profiles: dict[str, Any]
    class_distribution: dict[str, int]
    model_name: str
    decision_threshold: float
    model_comparison: list[dict[str, float | str]]
    confusion_matrix: list[list[int]]
    methodology_steps: list[str]


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"No": 0, "Yes": 1})
    return df


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    feature_df = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN], errors="ignore")
    numeric_features = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [col for col in feature_df.columns if col not in numeric_features]
    return numeric_features, categorical_features


def build_input_schema(df: pd.DataFrame) -> list[dict[str, Any]]:
    numeric_features, categorical_features = get_feature_columns(df)
    schema: list[dict[str, Any]] = []
    feature_df = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN], errors="ignore")

    for column in feature_df.columns:
        if column in categorical_features:
            options = sorted(feature_df[column].dropna().astype(str).unique().tolist())
            schema.append({"name": column, "type": "select", "options": options})
        else:
            schema.append({"name": column, "type": "number"})

    return schema


def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    numeric_features, categorical_features = get_feature_columns(df)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def build_candidate_models(feature_df: pd.DataFrame) -> dict[str, Pipeline]:
    preprocessor = build_preprocessor(feature_df)
    estimators = [
        (
            "lr",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
        ),
        (
            "rf",
            RandomForestClassifier(
                n_estimators=250,
                random_state=RANDOM_STATE,
                class_weight="balanced",
                n_jobs=1,
            ),
        ),
        ("gb", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ]

    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        random_state=RANDOM_STATE,
                        class_weight="balanced",
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "Stacked Ensemble": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("selector", HybridFeatureSelector()),
                (
                    "classifier",
                    StackingClassifier(
                        estimators=estimators,
                        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                        stack_method="predict_proba",
                        passthrough=False,
                        cv=5,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "Retrieval-Augmented Stacked Ensemble": Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("selector", HybridFeatureSelector(mi_top_k=30, rf_top_k=30, min_features=18)),
                (
                    "classifier",
                    StackingClassifier(
                        estimators=estimators,
                        final_estimator=LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                        stack_method="predict_proba",
                        passthrough=True,
                        cv=5,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def balance_training_data(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    train_df = x_train.copy()
    train_df[TARGET_COLUMN] = y_train.values

    majority = train_df[train_df[TARGET_COLUMN] == 0]
    minority = train_df[train_df[TARGET_COLUMN] == 1]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=RANDOM_STATE,
    )

    balanced_df = pd.concat([majority, minority_upsampled]).sample(frac=1, random_state=RANDOM_STATE)
    return balanced_df.drop(columns=[TARGET_COLUMN]), balanced_df[TARGET_COLUMN]


def evaluate_at_threshold(y_true: pd.Series, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
    }


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    best_threshold = 0.5
    best_metrics = evaluate_at_threshold(y_true, probabilities, best_threshold)
    best_score = 0.65 * best_metrics["f1"] + 0.35 * best_metrics["recall"]

    for threshold in np.arange(0.2, 0.61, 0.05):
        metrics = evaluate_at_threshold(y_true, probabilities, float(threshold))
        score = 0.65 * metrics["f1"] + 0.35 * metrics["recall"]
        if score > best_score:
            best_threshold = float(round(threshold, 2))
            best_metrics = metrics
            best_score = score

    return best_threshold, best_metrics


def get_selected_feature_names(model: Pipeline) -> list[str]:
    if "selector" not in model.named_steps:
        return []

    preprocessor = model.named_steps["preprocessor"]
    selector = model.named_steps["selector"]
    feature_names = preprocessor.get_feature_names_out()
    support = selector.get_support()
    return feature_names[support].tolist()


def get_feature_importance(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> list[dict[str, float]]:
    result = permutation_importance(
        model,
        x_test,
        y_test,
        n_repeats=5,
        random_state=RANDOM_STATE,
        scoring="f1",
        n_jobs=1,
    )
    top_indices = np.argsort(result.importances_mean)[::-1][:10]
    return [
        {
            "feature": x_test.columns[index],
            "importance": round(float(result.importances_mean[index]), 4),
        }
        for index in top_indices
    ]


def build_feature_profiles(df: pd.DataFrame, ranked_features: list[dict[str, float]]) -> dict[str, Any]:
    feature_df = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN], errors="ignore")
    churn_rate = float(df[TARGET_COLUMN].mean())
    profiles: dict[str, Any] = {"overall_churn_rate": round(churn_rate, 4)}

    for item in ranked_features[:8]:
        feature = item["feature"]
        if feature not in feature_df.columns:
            continue

        series = feature_df[feature]
        if pd.api.types.is_numeric_dtype(series):
            churn_median = float(pd.to_numeric(df.loc[df[TARGET_COLUMN] == 1, feature], errors="coerce").median())
            stay_median = float(pd.to_numeric(df.loc[df[TARGET_COLUMN] == 0, feature], errors="coerce").median())
            profiles[feature] = {
                "type": "numeric",
                "churn_median": round(churn_median, 2),
                "stay_median": round(stay_median, 2),
            }
        else:
            category_rates = (
                df.groupby(feature)[TARGET_COLUMN]
                .mean()
                .sort_values(ascending=False)
                .round(4)
                .to_dict()
            )
            profiles[feature] = {
                "type": "categorical",
                "rates": category_rates,
            }

    return profiles


def train_model(data_path: Path = DATA_PATH, artifact_path: Path = ARTIFACT_PATH) -> TrainingArtifacts:
    df = load_dataset(data_path)
    raw_x = df.drop(columns=DROP_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    x_train_valid, x_test_raw, y_train_valid, y_test = train_test_split(
        raw_x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    x_train_raw, x_valid_raw, y_train, y_valid = train_test_split(
        x_train_valid,
        y_train_valid,
        test_size=0.25,
        stratify=y_train_valid,
        random_state=RANDOM_STATE,
    )

    train_retriever = RetrievalFeatureAugmenter()
    x_train_aug = train_retriever.fit_transform_training(x_train_raw, y_train)
    x_valid_aug = train_retriever.transform(x_valid_raw)
    x_test_aug = train_retriever.transform(x_test_raw)

    candidate_models = build_candidate_models(x_train_aug)

    best_model_name = ""
    best_threshold = 0.5
    best_validation_score = -1.0
    best_model_template: Pipeline | None = None
    comparison_rows: list[dict[str, float | str]] = []

    for model_name, model in candidate_models.items():
        if model_name == "Retrieval-Augmented Stacked Ensemble":
            fit_x, fit_y = x_train_aug, y_train
        else:
            fit_x, fit_y = balance_training_data(x_train_aug, y_train)

        model.fit(fit_x, fit_y)
        valid_probabilities = model.predict_proba(x_valid_aug)[:, 1]
        threshold, valid_metrics = choose_threshold(y_valid, valid_probabilities)
        validation_score = 0.65 * valid_metrics["f1"] + 0.35 * valid_metrics["recall"]

        comparison_rows.append(
            {
                "model": model_name,
                "threshold": threshold,
                **valid_metrics,
            }
        )

        if model_name == "Retrieval-Augmented Stacked Ensemble":
            best_validation_score = validation_score
            best_model_name = model_name
            best_threshold = threshold
            best_model_template = candidate_models[model_name]

    if best_model_template is None:
        raise RuntimeError("No candidate model was selected.")

    final_retriever = RetrievalFeatureAugmenter()
    x_train_valid_aug = final_retriever.fit_transform_training(x_train_valid, y_train_valid)
    x_test_final_aug = final_retriever.transform(x_test_raw)

    final_model = clone(best_model_template)
    final_model.fit(x_train_valid_aug, y_train_valid)

    test_probabilities = final_model.predict_proba(x_test_final_aug)[:, 1]
    metrics = evaluate_at_threshold(y_test, test_probabilities, best_threshold)
    test_predictions = (test_probabilities >= best_threshold).astype(int)

    selected_feature_names = get_selected_feature_names(final_model)
    input_schema = build_input_schema(df)
    test_augmented_df = pd.concat([x_test_final_aug.copy(), y_test.rename(TARGET_COLUMN)], axis=1)
    raw_feature_importance = get_feature_importance(final_model, x_test_final_aug, y_test)
    feature_importance = raw_feature_importance
    feature_profiles = build_feature_profiles(test_augmented_df, raw_feature_importance)
    class_distribution = {
        "non_churn": int((df[TARGET_COLUMN] == 0).sum()),
        "churn": int((df[TARGET_COLUMN] == 1).sum()),
    }
    matrix = confusion_matrix(y_test, test_predictions).tolist()
    methodology_steps = [
        "Load and clean the telecom churn dataset",
        "Convert TotalCharges to numeric and separate target values",
        "Retrieve similar historical customers from the training set",
        "Generate neighborhood meta-features such as local churn rate and majority contract type",
        "Combine raw telecom features with retrieval-based neighborhood features",
        "Apply hybrid feature selection before the ensemble stage",
        "Train and tune the retrieval-augmented stacked ensemble",
        "Deploy the final retrieval-aware churn predictor with explanations",
    ]

    artifacts = TrainingArtifacts(
        model=final_model,
        retrieval_augmenter=final_retriever,
        metrics=metrics,
        input_schema=input_schema,
        selected_feature_names=selected_feature_names,
        feature_importance=feature_importance,
        raw_feature_importance=raw_feature_importance,
        feature_profiles=feature_profiles,
        class_distribution=class_distribution,
        model_name=best_model_name,
        decision_threshold=best_threshold,
        model_comparison=comparison_rows,
        confusion_matrix=matrix,
        methodology_steps=methodology_steps,
    )

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": artifacts.model,
            "retrieval_augmenter": artifacts.retrieval_augmenter,
            "metrics": artifacts.metrics,
            "input_schema": artifacts.input_schema,
            "selected_feature_names": artifacts.selected_feature_names,
            "feature_importance": artifacts.feature_importance,
            "raw_feature_importance": artifacts.raw_feature_importance,
            "feature_profiles": artifacts.feature_profiles,
            "class_distribution": artifacts.class_distribution,
            "model_name": artifacts.model_name,
            "decision_threshold": artifacts.decision_threshold,
            "model_comparison": artifacts.model_comparison,
            "confusion_matrix": artifacts.confusion_matrix,
            "methodology_steps": artifacts.methodology_steps,
        },
        artifact_path,
    )
    return artifacts


def load_artifacts(artifact_path: Path = ARTIFACT_PATH) -> dict[str, Any]:
    return joblib.load(artifact_path)


if __name__ == "__main__":
    training_artifacts = train_model()
    print("Training complete.")
    print(f"Saved bundle to: {ARTIFACT_PATH}")
    print(f"Selected model: {training_artifacts.model_name}")
    print(f"Threshold: {training_artifacts.decision_threshold}")
    print(f"Metrics: {training_artifacts.metrics}")
    