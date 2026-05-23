from __future__ import annotations

import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from flask import Flask, flash, redirect, render_template, request, url_for

from ml_pipeline import ARTIFACT_PATH, DATA_PATH, load_artifacts, train_model


app = Flask(__name__)
app.secret_key = "your_secret_key"

# Mock user data for login
users = {"user1": "password123"}

model_bundle: dict | None = None


def get_model_bundle() -> dict:
    global model_bundle
    if model_bundle is None:
        if not ARTIFACT_PATH.exists():
            train_model()
        model_bundle = load_artifacts()
        required_keys = {
            "metrics",
            "input_schema",
            "retrieval_augmenter",
            "selected_feature_names",
            "feature_importance",
            "raw_feature_importance",
            "feature_profiles",
            "class_distribution",
            "model_name",
            "decision_threshold",
            "model_comparison",
            "confusion_matrix",
            "methodology_steps",
        }
        if not required_keys.issubset(model_bundle.keys()):
            train_model()
            model_bundle = load_artifacts()
    return model_bundle


def build_prediction_input(form_data: dict[str, str], input_schema: list[dict]) -> dict:
    payload: dict[str, object] = {}

    for field in input_schema:
        name = field["name"]
        raw_value = form_data.get(name, "").strip()

        if not raw_value:
            raise ValueError(f"Please enter a value for '{name}'.")

        if field["type"] == "number":
            try:
                payload[name] = float(raw_value)
            except ValueError as exc:
                raise ValueError(f"'{raw_value}' must be numeric for '{name}'.") from exc
        else:
            payload[name] = raw_value

    return payload


def get_risk_band(probability: float) -> str:
    if probability >= 0.7:
        return "High"
    if probability >= 0.4:
        return "Medium"
    return "Low"


def generate_local_explanations(payload: dict, bundle: dict) -> tuple[list[str], list[str]]:
    profiles = bundle.get("feature_profiles", {})
    ranked_features = bundle.get("raw_feature_importance", [])
    overall_rate = profiles.get("overall_churn_rate", 0.0)
    risk_factors: list[str] = []
    protective_factors: list[str] = []

    for item in ranked_features[:6]:
        feature = item["feature"]
        profile = profiles.get(feature)
        value = payload.get(feature)
        if profile is None or value is None:
            continue

        label = feature.replace("_", " ")
        if feature == "neighbor_churn_rate":
            rate_value = float(value)
            if rate_value >= overall_rate + 0.1:
                risk_factors.append(
                    f"Similar historical customers had a high churn rate ({rate_value:.0%}), which pushes this prediction upward."
                )
            else:
                protective_factors.append(
                    f"Similar historical customers had a lower churn rate ({rate_value:.0%}), which supports retention."
                )
            continue
        if feature == "neighbor_majority_contract":
            risk_factors.append(
                f"The closest historical customers were mostly on {value} contracts, so local customer behavior influences the risk."
            )
            continue
        if feature == "neighbor_majority_payment":
            risk_factors.append(
                f"Similar customers commonly used {value} payment patterns, which the retrieval layer picked up."
            )
            continue
        if feature == "neighbor_majority_internet":
            risk_factors.append(
                f"The nearest customer group mostly used {value}, adding neighborhood context to the score."
            )
            continue
        if profile["type"] == "numeric":
            churn_gap = abs(float(value) - profile["churn_median"])
            stay_gap = abs(float(value) - profile["stay_median"])
            if churn_gap + 1e-9 < stay_gap:
                risk_factors.append(
                    f"{label} is closer to the churned-customer pattern ({value} vs churn median {profile['churn_median']})."
                )
            else:
                protective_factors.append(
                    f"{label} is closer to the retained-customer pattern ({value} vs stay median {profile['stay_median']})."
                )
        else:
            rate = profile["rates"].get(str(value))
            if rate is None:
                continue
            if rate >= overall_rate + 0.08:
                risk_factors.append(
                    f"{label} = {value} has a higher churn rate in the dataset ({rate:.0%})."
                )
            elif rate <= max(overall_rate - 0.08, 0):
                protective_factors.append(
                    f"{label} = {value} is usually linked with better retention ({rate:.0%} churn rate)."
                )

    if not risk_factors:
        risk_factors.append("No single field stood out as a dominant churn signal, so the score comes from several smaller effects.")
    if not protective_factors:
        protective_factors.append("There were no strong retention signals among the top-ranked features for this customer.")

    return risk_factors[:3], protective_factors[:3]


@app.route("/")
def home():
    bundle = get_model_bundle()
    return render_template(
        "index.html",
        metrics=bundle["metrics"],
        class_distribution=bundle["class_distribution"],
        top_features=bundle["raw_feature_importance"][:5],
        model_name=bundle["model_name"],
        decision_threshold=bundle["decision_threshold"],
        model_comparison=bundle["model_comparison"],
    )


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        users[username] = password
        flash("Registration successful!", "success")
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username in users and users[username] == password:
            return redirect(url_for("prediction"))

        flash("Invalid username or password", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    flash("You have been logged out.", "success")
    return redirect(url_for("home"))


@app.route("/prediction", methods=["GET", "POST"])
def prediction():
    bundle = get_model_bundle()
    input_schema = bundle["input_schema"]

    if request.method == "POST":
        try:
            payload = build_prediction_input(request.form, input_schema)
            input_frame = pd.DataFrame([payload])
            augmented_input = bundle["retrieval_augmenter"].transform(input_frame)
            probability = bundle["model"].predict_proba(augmented_input)[0][1]
            prediction_value = int(probability >= bundle["decision_threshold"])
            risk_band = get_risk_band(probability)
            explanation_payload = {**payload, **augmented_input.iloc[0].to_dict()}
            risk_factors, protective_factors = generate_local_explanations(explanation_payload, bundle)

            result_text = "Yes (Churn)" if prediction_value == 1 else "No (Not Churn)"
            probability_percent = f"{probability * 100:.2f}%"

            return render_template(
                "prediction.html",
                result=result_text,
                probability=probability_percent,
                probability_value=round(probability * 100, 2),
                risk_band=risk_band,
                input_fields=input_schema,
                metrics=bundle["metrics"],
                feature_importance=bundle["feature_importance"],
                selected_features=bundle["selected_feature_names"][:12],
                risk_factors=risk_factors,
                protective_factors=protective_factors,
                values=payload,
                model_name=bundle["model_name"],
                decision_threshold=bundle["decision_threshold"],
                model_comparison=bundle["model_comparison"],
            )
        except ValueError as exc:
            return render_template(
                "prediction.html",
                error=str(exc),
                input_fields=input_schema,
                metrics=bundle["metrics"],
                feature_importance=bundle["feature_importance"],
                selected_features=bundle["selected_feature_names"][:12],
                values=request.form,
                model_name=bundle["model_name"],
                decision_threshold=bundle["decision_threshold"],
                model_comparison=bundle["model_comparison"],
            )

    return render_template(
        "prediction.html",
        input_fields=input_schema,
        metrics=bundle["metrics"],
        feature_importance=bundle["feature_importance"],
        selected_features=bundle["selected_feature_names"][:12],
        values={},
        model_name=bundle["model_name"],
        decision_threshold=bundle["decision_threshold"],
        model_comparison=bundle["model_comparison"],
    )


@app.route("/graph")
def graph():
    data = pd.read_csv(DATA_PATH)
    bundle = get_model_bundle()

    sns.set(style="white", palette="deep", color_codes=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    sns.countplot(x="Churn", data=data, ax=axes[0, 0])
    axes[0, 0].set_title("Churn Distribution")

    sns.countplot(x="Contract", hue="Churn", data=data, ax=axes[0, 1])
    axes[0, 1].set_title("Contract vs Churn")
    axes[0, 1].tick_params(axis="x", rotation=20)

    metric_names = list(bundle["metrics"].keys())
    metric_values = list(bundle["metrics"].values())
    sns.barplot(x=metric_names, y=metric_values, ax=axes[1, 0], hue=metric_names, legend=False)
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].set_title("Model Metrics")
    axes[1, 0].set_ylabel("Score")

    top_features = bundle["raw_feature_importance"][:5]
    sns.barplot(
        x=[item["importance"] for item in top_features],
        y=[item["feature"] for item in top_features],
        ax=axes[1, 1],
        hue=[item["feature"] for item in top_features],
        legend=False,
    )
    axes[1, 1].set_title("Top Raw Features")
    axes[1, 1].set_xlabel("Permutation Importance")

    img = io.BytesIO()
    plt.tight_layout()
    plt.savefig(img, format="png")
    plt.close(fig)
    img.seek(0)
    plot_data = base64.b64encode(img.getvalue()).decode("utf8")
    return render_template(
        "graph.html",
        plot_data=plot_data,
        metrics=bundle["metrics"],
        class_distribution=bundle["class_distribution"],
        model_name=bundle["model_name"],
        decision_threshold=bundle["decision_threshold"],
        model_comparison=bundle["model_comparison"],
    )


@app.route("/results")
def results():
    bundle = get_model_bundle()
    return render_template(
        "results.html",
        metrics=bundle["metrics"],
        class_distribution=bundle["class_distribution"],
        model_name=bundle["model_name"],
        decision_threshold=bundle["decision_threshold"],
        model_comparison=bundle["model_comparison"],
        confusion_matrix=bundle["confusion_matrix"],
        methodology_steps=bundle["methodology_steps"],
        top_features=bundle["raw_feature_importance"][:8],
    )


if __name__ == "__main__":
    app.run(debug=True)
