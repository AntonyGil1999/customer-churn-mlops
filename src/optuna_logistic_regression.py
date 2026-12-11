#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TP MLOps - Logistic Regression (étudiant B).

Optimisation des hyperparamètres d'une régression logistique avec Optuna,
suivi des expériences avec MLflow (conventions communes : CONVENTIONS.md).

Lancement (serveur MLflow démarré sur http://127.0.0.1:5000) :
    python src/optuna_logistic_regression.py
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")  # graphiques enregistrés dans des fichiers, sans fenêtre à l'écran
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import optuna
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    RocCurveDisplay, ConfusionMatrixDisplay,
)

from data_prep import get_datasets


# 0. CONFIGURATION (section 3 du TP)
TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
STUDY_NAME = "study_LogisticRegression"
N_TRIALS = 30
SEED = 42
TAGS = {"model_type": "LogisticRegression", "student": "B"}

# Ensembles de données : chargés dans la partie EXÉCUTION (voir en bas).
X_train = X_val = y_train = y_val = None


# 1. MÉTRIQUES
def calculer_metriques(y_true, y_pred, y_proba):
    """Les 5 métriques du TP, sous les noms fixés dans CONVENTIONS.md."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


# 2. GRAPHIQUES (artéfacts, section 4.1.4.d du TP)
def enregistrer_graphiques(y_true, y_pred, y_proba):
    """Crée la courbe ROC et la matrice de confusion, puis les envoie à MLflow."""
    with TemporaryDirectory() as dossier:
        dossier = Path(dossier)

        fig, ax = plt.subplots()
        RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax)
        ax.set_title("Courbe ROC (validation)")
        fig.tight_layout()
        fig.savefig(dossier / "roc_curve.png")
        mlflow.log_artifact(str(dossier / "roc_curve.png"))
        plt.close(fig)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax)
        ax.set_title("Matrice de confusion (validation)")
        fig.tight_layout()
        fig.savefig(dossier / "confusion_matrix.png")
        mlflow.log_artifact(str(dossier / "confusion_matrix.png"))
        plt.close(fig)


# 3. FONCTION OBJECTIVE (sections 4.1 et 4.2 du TP)
def objective_lr(trial):
    """Un essai Optuna = un run enfant MLflow : hyperparamètres -> modèle -> F1 de validation."""

    # a. Hyperparamètres proposés par Optuna (intervalles de l'énoncé, section 4.1.2)
    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "solver": trial.suggest_categorical("solver", ["liblinear", "lbfgs"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "max_iter": 1000,
        "random_state": SEED,
    }
    # penalty="l2" est demandé par l'énoncé. Dans scikit-learn 1.9, l'argument
    # `penalty` est obsolète et L2 est appliquée par défaut : on ne le passe pas
    # au modèle, mais on le garde dans le dictionnaire enregistré dans MLflow.
    params_a_enregistrer = {**params, "penalty": "l2"}

    # Run enfant MLflow : un par essai, rangé sous le run parent de la study (section 4.2)
    with mlflow.start_run(nested=True, run_name=f"trial_{trial.number}") as child_run:
        mlflow.set_tags(TAGS)

        # 4.a Paramètres (dictionnaire Python)
        mlflow.log_params(params_a_enregistrer)

        # b. Construction du modèle
        model = LogisticRegression(**params)

        # c. Entraînement sur le train
        model.fit(X_train, y_train)

        # d. Prédictions sur la validation
        y_pred = model.predict(X_val)               # classes 0/1 (seuil 0,5)
        y_proba = model.predict_proba(X_val)[:, 1]  # probabilité de churn (pour la ROC-AUC)

        # e. Métriques d'évaluation, puis 4.b : enregistrement dans MLflow
        metriques = calculer_metriques(y_val, y_pred, y_proba)
        mlflow.log_metrics(metriques)

        # 4.c Modèle entraîné, au format MLflow Model
        model_info = mlflow.sklearn.log_model(
            model, name="model", input_example=X_train.head(3),
        )

        # 4.d Courbe ROC et matrice de confusion, comme artéfacts
        enregistrer_graphiques(y_val, y_pred, y_proba)

        # Pour retrouver ce run et ce modèle depuis la study (sections 5 et 6)
        trial.set_user_attr("run_id", child_run.info.run_id)
        trial.set_user_attr("model_uri", model_info.model_uri)

    # Le F1-score est la métrique optimisée par Optuna
    return metriques["f1_score"]


# 4. EXÉCUTION
if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()

    mlflow.set_tracking_uri(uri=TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective_lr, n_trials=N_TRIALS)

    print(f"\n{STUDY_NAME}")
    print(f"Meilleur F1 (validation) : {study.best_value:.4f}")
    print(f"Meilleurs hyperparamètres : {study.best_params}")
