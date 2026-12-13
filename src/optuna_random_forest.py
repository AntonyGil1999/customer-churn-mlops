#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP MLOps - Random Forest."""

import argparse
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


X_train = X_val = y_train = y_val = None


# 1. RANDOM FOREST
def objective_rf(trial):
    if any(data is None for data in (X_train, X_val, y_train, y_val)):
        raise RuntimeError("Initialiser X_train, X_val, y_train et y_val avec get_datasets() avant objective_rf().")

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
            trials = study.trials_dataframe()
            trials["n_trials"] = trials["number"] + 1
            trials["best_f1_score"] = trials["value"].cummax()
            trials["cumulative_duration_seconds"] = trials["duration"].dt.total_seconds().cumsum()
            trials.to_csv(dossier / "trials.csv", index=False)
            mlflow.log_artifact(str(dossier / "trials.csv"))

            budgets = sorted({n for n in [10, 20, 30, 50, 100, n_trials] if n <= n_trials})
            comparaison = trials.loc[trials["n_trials"].isin(budgets),
                                     ["n_trials", "best_f1_score", "cumulative_duration_seconds"]]
            comparaison.to_csv(dossier / "trial_budgets.csv", index=False)
            mlflow.log_artifact(str(dossier / "trial_budgets.csv"))

            fig, ax = plt.subplots()
            ax.plot([trial.number for trial in study.trials],
                    [trial.value for trial in study.trials], marker="o")
            ax.set(xlabel="Trial", ylabel="F1-score de validation",
                   title="Random Forest")
            fig.tight_layout()
            fig.savefig(dossier / "f1_by_trial.png")
            mlflow.log_artifact(str(dossier / "f1_by_trial.png"))
            plt.close(fig)

            fig, ax = plt.subplots()
            ax.plot(trials["n_trials"], trials["best_f1_score"])
            ax.set(xlabel="Nombre d'essais effectues", ylabel="Meilleur F1-score de validation",
                   title="Gain obtenu en augmentant le budget Optuna")
            fig.tight_layout()
            fig.savefig(dossier / "best_f1_by_budget.png")
            mlflow.log_artifact(str(dossier / "best_f1_by_budget.png"))
            plt.close(fig)

    print(f"\n{name}")
    print(f"Meilleur F1 : {study.best_value:.4f}")
    print(f"Meilleurs parametres : {best_params}")
    print(f"Meilleure configuration : trial_{study.best_trial.number}")
    print("\nComparaison des budgets :")
    print(comparaison.to_string(index=False))
    return study


# 3. EXECUTION
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Optimisation Random Forest avec Optuna et MLflow")
    parser.add_argument("--n-trials", "--trials", type=int, default=30,
                        help="Nombre d'essais Optuna (30 par defaut pour le TP)")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000",
                        help="Adresse du serveur MLflow (port 5000 par defaut)")
    args = parser.parse_args()
    if args.n_trials < 1:
        parser.error("Le nombre d'essais doit etre au moins egal a 1.")

    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()

    mlflow.set_tracking_uri(uri=args.tracking_uri)
    mlflow.set_experiment("Telco_Customer_Churn_Optuna")

    study = run_study("study_RandomForest", objective_rf, n_trials=args.n_trials)
