
# ============================================================
# 1. IMPORTATIONS ET CONFIGURATION DU PROJET
# ============================================================
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
print("RACINE DU PROJET :", PROJECT_ROOT)
print("DOSSIER SRC EXISTE :", (PROJECT_ROOT / "src").exists())
print("CHEMIN DANS PYTHON :", sys.path[0])

import sys
import os
import gc
from pathlib import Path

import tempfile
import optuna
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from src.preprocessing import (
    load_and_split,
    create_preprocessor
)



# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

(
    X_train,
    X_valid,
    X_test,
    y_train,
    y_valid,
    y_test
) = load_and_split()

print("Données chargées avec succès !")
print("Train :", X_train.shape)
print("Validation :", X_valid.shape)
print("Test :", X_test.shape)


# ============================================================
# 3. CONFIGURATION MLFLOW
# ============================================================

mlflow.set_tracking_uri("http://127.0.0.1:5000")

mlflow.set_experiment(
    "Telco_Customer_Churn_Optuna"
)


# ============================================================
# 4. CONFIGURATION OPTUNA
# ============================================================

OPTUNA_DB = PROJECT_ROOT / "optuna_xgboost_v2.db"

STUDY_NAME = "XGBoost_Optimization_V2"

TARGET_TRIALS = 30

storage_url = "sqlite:///" + OPTUNA_DB.as_posix()


# ============================================================
# 5. FONCTION OBJECTIVE
# ============================================================

def objective(trial):

    print(f"\nDébut du trial {trial.number}")

    # Hyperparamètres à optimiser

    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", 50, 300
        ),

        "max_depth": trial.suggest_int(
            "max_depth", 2, 10
        ),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True
        ),

        "subsample": trial.suggest_float(
            "subsample", 0.6, 1.0
        ),

        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.6, 1.0
        ),

        "min_child_weight": trial.suggest_int(
            "min_child_weight", 1, 10
        )
    }

    # Création du modèle XGBoost

    classifier = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=2,
        tree_method="hist"
    )

    # Pipeline de prétraitement et classification

    model = Pipeline([
        (
            "preprocessor",
            create_preprocessor(X_train)
        ),
        (
            "classifier",
            classifier
        )
    ])

    # Création d'un Child Run dans MLflow

    with mlflow.start_run(
        nested=True,
        run_name=f"trial_{trial.number}"
    ):

        # Entraînement

        model.fit(X_train, y_train)

        # Prédictions

        predictions = model.predict(X_valid)

        probabilities = model.predict_proba(
            X_valid
        )[:, 1]

        # Calcul des métriques

        metrics = {
            "accuracy": accuracy_score(
                y_valid, predictions
            ),

            "precision": precision_score(
                y_valid,
                predictions,
                zero_division=0
            ),

            "recall": recall_score(
                y_valid,
                predictions,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_valid, predictions,
                zero_division=0
            ),

            "roc_auc": roc_auc_score(
                y_valid, probabilities
            )
        }

        # Enregistrement dans MLflow

        mlflow.log_params(params)

        mlflow.log_metrics(metrics)

        mlflow.set_tag(
            "model",
            "XGBoost"
        )

        mlflow.set_tag(
            "trial_number",
            str(trial.number)
        )

        # Résultat du trial

        print(
            f"Trial {trial.number} terminé | "
            f"F1-score : {metrics['f1_score']:.4f}"
        )

        return metrics["f1_score"]


# ============================================================
# 6. OPTIMISATION AVEC OPTUNA ET MLFLOW
# ============================================================

def main():

    print("\n===== OPTIMISATION XGBOOST V2 =====")

    # Etude persistante : les essais terminés
    # restent disponibles après un redémarrage.

    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="maximize",
        storage=storage_url,
        load_if_exists=True
    )

    # Compter uniquement les essais réussis

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )

    remaining_trials = max(
        0,
        TARGET_TRIALS - completed_trials
    )

    print(
        f"\nEssais déjà terminés : {completed_trials}"
    )

    print(
        f"Essais restants : {remaining_trials}"
    )

    # Parent Run MLflow

    if remaining_trials > 0:

        with mlflow.start_run(
            run_name="study_XGBoost_V2"
        ):

            mlflow.log_param(
                "model_type", "XGBoost"
            )

            mlflow.log_param(
                "target_trials", TARGET_TRIALS
            )

            # Lancement de l'optimisation

            study.optimize(
                objective,
                n_trials=remaining_trials,
                gc_after_trial=True,
                n_jobs=1
            )

            # Enregistrement des meilleurs résultats

            mlflow.log_metric(
                "best_f1_score",
                study.best_value
            )

            mlflow.log_params({
                "best_" + key: value
                for key, value in study.best_params.items()
            })

    # Affichage des résultats

    print("\n===== RESULTATS FINAUX =====")

    completed_trials = sum(
        trial.state == optuna.trial.TrialState.COMPLETE
        for trial in study.trials
    )

    print(
        f"Nombre d'essais réussis : "
        f"{completed_trials}/{TARGET_TRIALS}"
    )

    if completed_trials > 0:

        print("\nMeilleurs paramètres :")
        print(study.best_params)

        print("\nMeilleur F1-score :")
        print(study.best_value)

    else:

        print("Aucun essai réussi pour le moment.")

    gc.collect()


# ============================================================
# 7. EXECUTION DU PROGRAMME
# ============================================================

if __name__ == "__main__":
    main()
