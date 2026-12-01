#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP MLOps - Random Forest."""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

from data_prep import get_datasets


# 1. RANDOM FOREST
def objective_rf(trial):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "random_state": 42,
        "n_jobs": -1,
    }

    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        mlflow.set_tags({"model_type": "RandomForest", "student": "A"})
        mlflow.log_params(params)

        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        metriques = {
            "accuracy": accuracy_score(y_val, y_pred),
            "precision": precision_score(y_val, y_pred, zero_division=0),
            "recall": recall_score(y_val, y_pred, zero_division=0),
            "f1_score": f1_score(y_val, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_val, y_proba),
        }
        mlflow.log_metrics(metriques)
        model_info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

        with TemporaryDirectory() as dossier:
            dossier = Path(dossier)

            fig, ax = plt.subplots()
            RocCurveDisplay.from_predictions(y_val, y_proba, ax=ax)
            fig.tight_layout()
            fig.savefig(dossier / "roc_curve.png")
            mlflow.log_artifact(str(dossier / "roc_curve.png"))
            plt.close(fig)

            fig, ax = plt.subplots()
            ConfusionMatrixDisplay.from_predictions(y_val, y_pred, ax=ax)
            fig.tight_layout()
            fig.savefig(dossier / "confusion_matrix.png")
            mlflow.log_artifact(str(dossier / "confusion_matrix.png"))
            plt.close(fig)

        trial.set_user_attr("run_id", child_run.info.run_id)
        trial.set_user_attr("model_uri", model_info.model_uri)
        return metriques["f1_score"]


# 2. RUN STUDY
def run_study(name, objective, n_trials=30):

    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"model_type": "RandomForest", "student": "A"})
        mlflow.log_param("n_trials", n_trials)

        sampler = optuna.samplers.TPESampler(seed=42)
        study = optuna.create_study(
            study_name=name,
            direction="maximize",
            sampler=sampler,
        )
        study.optimize(objective, n_trials=n_trials)

        best_params = {**study.best_params, "random_state": 42, "n_jobs": -1}
        mlflow.log_params({f"best_{key}": value for key, value in best_params.items()})
        mlflow.log_metric("best_f1_score", study.best_value)
        mlflow.set_tag("best_child_run_id", study.best_trial.user_attrs["run_id"])

        with TemporaryDirectory() as dossier:
            dossier = Path(dossier)
            study.trials_dataframe().to_csv(dossier / "trials.csv", index=False)
            mlflow.log_artifact(str(dossier / "trials.csv"))

            fig, ax = plt.subplots()
            ax.plot([trial.number for trial in study.trials],
                    [trial.value for trial in study.trials], marker="o")
            ax.set(xlabel="Trial", ylabel="F1-score de validation",
                   title="Random Forest")
            fig.tight_layout()
            fig.savefig(dossier / "f1_by_trial.png")
            mlflow.log_artifact(str(dossier / "f1_by_trial.png"))
            plt.close(fig)

    print(f"\n{name}")
    print(f"Best F1: {study.best_value:.4f}")
    print(f"Best params: {best_params}")
    return study


# 3. EXECUTION
if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()

    mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
    mlflow.set_experiment("Telco_Customer_Churn_Optuna")

    study = run_study("study_RandomForest", objective_rf)
