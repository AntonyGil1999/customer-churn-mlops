#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluation finale du modele choisi apres comparaison sur Validation."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

from data_prep import get_final_datasets


def build_model(model_type, params):
    weight = params.get("class_weight")
    weight = None if weight in (None, "None", "null") else weight
    if model_type == "RandomForest":
        values = {key: int(params[key]) for key in [
            "n_estimators", "max_depth", "min_samples_split", "min_samples_leaf"
        ]}
        values.update(max_features=params["max_features"], class_weight=weight,
                      random_state=int(params.get("random_state", 42)),
                      n_jobs=int(params.get("n_jobs", -1)))
        return RandomForestClassifier(**values)
    if model_type == "LogisticRegression":
        if params.get("penalty", "l2") != "l2":
            raise ValueError("La convention commune impose la penalite l2.")
        return LogisticRegression(
            C=float(params["C"]), solver=params["solver"], class_weight=weight,
            max_iter=int(params.get("max_iter", 1000)),
            random_state=int(params.get("random_state", 42)),
        )
    raise ValueError("model_type doit etre RandomForest ou LogisticRegression.")


def evaluate_selected(source_run, execute=False):
    model_type = source_run.data.tags.get("model_type")
    if source_run.info.status != "FINISHED" or "f1_score" not in source_run.data.metrics:
        raise ValueError("Choisir un essai de validation termine, avec sa metrique f1_score.")
    if not source_run.data.tags.get("mlflow.parentRunId"):
        raise ValueError("Indiquer le run enfant selectionne, pas le run parent.")
    model = build_model(model_type, source_run.data.params)
    print("Modele selectionne :", model_type)
    print("Run de validation :", source_run.info.run_id)
    print("F1 de validation :", source_run.data.metrics["f1_score"])
    print("Parametres :", source_run.data.params)

    if not execute:
        print("Preparation uniquement : aucun acces aux ensembles et aucune evaluation Test.")
        print("Apres comparaison des deux modeles, ajouter --execute-after-comparison.")
        return None

    X_train_full, X_test, y_train_full, y_test = get_final_datasets()
    with mlflow.start_run(run_name=f"final_{model_type}") as final_run:
        mlflow.set_tags({"model_type": model_type,
                         "student": "A" if model_type == "RandomForest" else "B",
                         "phase": "final_test",
                         "source_validation_run_id": source_run.info.run_id})
        mlflow.log_params(source_run.data.params)
        # Le module commun reajuste le scaler sur Train + Validation.
        model.fit(X_train_full, y_train_full)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        metriques = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred, zero_division=0),
            "test_recall": recall_score(y_test, y_pred, zero_division=0),
            "test_f1_score": f1_score(y_test, y_pred, zero_division=0),
            "test_roc_auc": roc_auc_score(y_test, y_proba),
        }
        mlflow.log_metrics(metriques)
        trusted = ["sklearn.tree._tree.Tree"] if model_type == "RandomForest" else None
        info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train_full.head(3),
            skops_trusted_types=trusted,
        )
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, display in [
                ("roc_curve.png", lambda ax: RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax)),
                ("confusion_matrix.png", lambda ax: ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)),
            ]:
                fig, ax = plt.subplots()
                display(ax)
                fig.tight_layout()
                fig.savefig(folder / name)
                mlflow.log_artifact(str(folder / name))
                plt.close(fig)
            version = mlflow.register_model(info.model_uri, "telco_churn_best_model")
            result = {
                "source_validation_run_id": source_run.info.run_id,
                "final_run_id": final_run.info.run_id,
                "model_type": model_type, "metrics": metriques,
                "model_uri": info.model_uri,
                "registry_name": version.name, "registry_version": str(version.version),
                "input_format": "Colonnes encodees et normalisees par src/data_prep.py",
            }
            (folder / "results_final.json").write_text(json.dumps(result, indent=2))
            mlflow.log_artifact(str(folder / "results_final.json"))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run-id", required=True, help="Run enfant choisi apres comparaison")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000")
    parser.add_argument("--execute-after-comparison", action="store_true",
                        help="Reentrainer et evaluer sur Test apres le choix commun")
    args = parser.parse_args()
    mlflow.set_tracking_uri(args.tracking_uri)
    experiment = mlflow.set_experiment("Telco_Customer_Churn_Optuna")
    source = mlflow.MlflowClient().get_run(args.source_run_id)
    if source.info.experiment_id != experiment.experiment_id:
        raise ValueError("Le run doit appartenir a Telco_Customer_Churn_Optuna.")
    evaluate_selected(source, execute=args.execute_after_comparison)
