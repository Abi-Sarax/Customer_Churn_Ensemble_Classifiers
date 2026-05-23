# A Retrieval-Augmented Explainable Stacked Ensemble for Telecom Customer Churn Prediction

This project implements a Flask-based telecom churn prediction system using a retrieval-augmented stacked ensemble approach. It includes data preprocessing, imbalance handling, feature selection, model comparison with retrieval augmentation, threshold tuning, explainable prediction output, and a web interface for demo and presentation.

## What The Project Does

- predicts whether a telecom customer is likely to churn
- shows churn probability and risk band
- explains the main customer-level reasons behind the prediction
- compares multiple candidate models and deploys the strongest one
- presents analytics and final results through Flask pages

## Current Model Workflow

1. Load and clean the telecom churn dataset
2. Convert `TotalCharges` to numeric and encode the target
3. Retrieve similar historical customers using Nearest Neighbors
4. Generate neighborhood meta-features (local churn rate, majority contract type, etc.)
5. Preprocess numeric and categorical features
6. Apply hybrid feature selection (Mutual Information + Random Forest)
7. Compare Logistic Regression, Random Forest, Gradient Boosting, and Retrieval-Augmented Stacked Ensemble
8. Tune the decision threshold on validation data
7. Deploy the best model and save the trained artifact

## Main Files

- `app.py` - Flask routes and prediction flow
- `ml_pipeline.py` - model training, comparison, threshold tuning, and artifact generation
- `templates/` - UI pages
- `static/styles.css` - app styling
- `artifacts/churn_bundle.joblib` - saved trained model bundle

## Pages

- `/` - project dashboard
- `/prediction` - customer prediction form and explanation
- `/graph` - analytics view
- `/results` - final results and report-style summary

## Run Locally

```powershell
.\venv\Scripts\python app.py
```

Then open:

`http://127.0.0.1:5000/`

## Notes For Submission

- dataset kept telecom-specific for scope and completion speed
- deployed model is selected from benchmarked candidates, not hardcoded
- threshold is tuned for stronger churn recall
- the web app is intended for project demo, viva, and screenshots
