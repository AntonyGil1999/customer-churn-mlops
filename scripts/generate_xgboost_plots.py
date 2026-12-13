
import mlflow
import mlflow.sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from src.preprocessing import load_and_split, create_preprocessor

# 1. Charger les données
X_train, X_valid, X_test, y_train, y_valid, y_test = load_and_split()

# 2. Reprendre les meilleurs paramètres de trial_10
params = {
    "n_estimators": 112,
    "max_depth": 5,
    "learning_rate": 0.050581442690996896,
    "subsample": 0.7672300125543542,
    "colsample_bytree": 0.6997183653000819,
    "min_child_weight": 7,
    "random_state": 42,
    "n_jobs": -1,
    "eval_metric": "logloss"
}

# 3. Reconstruire et entraîner le modèle
classifier = XGBClassifier(**params)

model = Pipeline([
    ("preprocessor", create_preprocessor(X_train)),
    ("classifier", classifier)
])

model.fit(X_train, y_train)

# 4. Prédictions sur validation
predictions = model.predict(X_valid)
probabilities = model.predict_proba(X_valid)[:, 1]

# 5. Retrouver le run trial_10 dans MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")

with mlflow.start_run(run_name="XGBoost_trial_10_artifacts"):

    mlflow.log_params(params)

    # Matrice de confusion
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_valid, predictions, ax=ax_cm, cmap="Blues"
    )
    ax_cm.set_title("Matrice de confusion - XGBoost Trial 10")
    mlflow.log_figure(fig_cm, "confusion_matrix.png")
    plt.close(fig_cm)

    # Courbe ROC
    fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(
        y_valid, probabilities, ax=ax_roc
    )
    ax_roc.set_title("Courbe ROC - XGBoost Trial 10")
    mlflow.log_figure(fig_roc, "roc_curve.png")
    plt.close(fig_roc)

print("Les deux graphiques ont été enregistrés dans MLflow.")
