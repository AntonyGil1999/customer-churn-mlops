
"""TP MLOps - XGBoost (étudiant C - Myriam).

Optimisation des hyperparamètres avec Optuna
et suivi des expériences avec MLflow.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mlflow
import mlflow.xgboost
import optuna

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
    ConfusionMatrixDisplay,
)

from data_prep import get_datasets


# ============================================================
# 0. CONFIGURATION
# ============================================================

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Customer_Churn_Optuna"
STUDY_NAME = "study_XGBoost"
N_TRIALS = 30
SEED = 42

TAGS = {
    "model_type": "XGBoost",
    "student": "C",
}

FIXED_PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": SEED,
    "n_jobs": 2,
    "tree_method": "hist",
}

X_train = X_val = y_train = y_val = None


# ============================================================
# 1. METRIQUES
# ============================================================

def calculer_metriques(y_true, y_pred, y_proba):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }


# ============================================================
# 2. GRAPHIQUES
# ============================================================

def enregistrer_graphiques(y_true, y_pred, y_proba):

    with TemporaryDirectory() as dossier:
        dossier = Path(dossier)

        fig, ax = plt.subplots()
        RocCurveDisplay.from_predictions(
            y_true, y_proba, ax=ax
        )
        ax.set_title("Courbe ROC (validation)")
        fig.tight_layout()
        fig.savefig(dossier / "roc_curve.png")
        mlflow.log_artifact(str(dossier / "roc_curve.png"))
        plt.close(fig)

        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred, ax=ax
        )
        ax.set_title("Matrice de confusion (validation)")
        fig.tight_layout()
        fig.savefig(dossier / "confusion_matrix.png")
        mlflow.log_artifact(
            str(dossier / "confusion_matrix.png")
        )
        plt.close(fig)


# ============================================================
# 3. OBJECTIVE XGBOOST
# ============================================================

def objective_xgb(trial):

    if any(
        data is None
        for data in (X_train, X_val, y_train, y_val)
    ):
        raise RuntimeError(
            "Les données doivent être chargées avec get_datasets()."
        )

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
        ),
        **FIXED_PARAMS,
    }

    # Run enfant MLflow
    with mlflow.start_run(
        nested=True,
        run_name=f"trial_{trial.number}"
    ) as child_run:

        mlflow.set_tags(TAGS)
        mlflow.log_params(params)

        # Construction et entraînement
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)

        # Prédictions sur la validation
        y_pred = model.predict(X_val)
        y_proba = model.predict_proba(X_val)[:, 1]

        # Métriques
        metriques = calculer_metriques(
            y_val, y_pred, y_proba
        )

        mlflow.log_metrics(metriques)

        # Enregistrement du modèle
        model_info = mlflow.xgboost.log_model(
            model,
            name="model",
            input_example=X_train.head(3),
        )

        # Artefacts
        enregistrer_graphiques(
            y_val, y_pred, y_proba
        )

        # Liaison Optuna / MLflow
        trial.set_user_attr(
            "run_id", child_run.info.run_id
        )
        trial.set_user_attr(
            "model_uri", model_info.model_uri
        )

        print(
            f"Trial {trial.number} | "
            f"F1-score : {metriques['f1_score']:.4f}"
        )

    return metriques["f1_score"]


# ============================================================
# 4. RUN PARENT ET STUDY OPTUNA
# ============================================================

def run_study(name, objective, n_trials=N_TRIALS):

    with mlflow.start_run(run_name=name):

        mlflow.set_tags(TAGS)
        mlflow.log_param("n_trials", n_trials)

        study = optuna.create_study(
            study_name=name,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=SEED
            ),
        )

        study.optimize(
            objective,
            n_trials=n_trials,
            gc_after_trial=True,
            n_jobs=1,
        )

        # Meilleurs hyperparamètres, valeurs fixes comprises
        best_params = {
            **study.best_params,
            **FIXED_PARAMS,
        }

        mlflow.log_params({
            f"best_{key}": value
            for key, value in best_params.items()
        })

        mlflow.log_metric(
            "best_f1_score", study.best_value
        )

        mlflow.set_tag(
            "best_child_run_id",
            study.best_trial.user_attrs["run_id"],
        )

        # Artefacts du run parent
        with TemporaryDirectory() as dossier:

            dossier = Path(dossier)

            study.trials_dataframe().to_csv(
                dossier / "trials.csv",
                index=False,
            )
            mlflow.log_artifact(
                str(dossier / "trials.csv")
            )

            trials_reussis = [
                t for t in study.trials
                if t.value is not None
            ]

            numeros = [t.number for t in trials_reussis]
            valeurs = [t.value for t in trials_reussis]

            meilleur_jusque_la = [
                max(valeurs[:i + 1])
                for i in range(len(valeurs))
            ]

            fig, ax = plt.subplots()
            ax.plot(
                numeros, valeurs,
                marker="o",
                label="F1 de l'essai",
            )
            ax.plot(
                numeros, meilleur_jusque_la,
                linestyle="--",
                label="Meilleur F1 jusque-là",
            )
            ax.set(
                xlabel="Trial",
                ylabel="F1-score de validation",
                title="XGBoost",
            )
            ax.legend()
            fig.tight_layout()
            fig.savefig(dossier / "f1_by_trial.png")
            mlflow.log_artifact(
                str(dossier / "f1_by_trial.png")
            )
            plt.close(fig)

    print(f"\n{name}")
    print(
        f"Meilleur F1 : {study.best_value:.4f} "
        f"(trial {study.best_trial.number})"
    )
    print(f"Meilleurs paramètres : {best_params}")

    return study


# ============================================================
# 5. EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Optimisation XGBoost avec Optuna et MLflow"
    )

    parser.add_argument(
        "--tracking-uri",
        default=TRACKING_URI,
        help="Adresse du serveur MLflow",
    )

    args = parser.parse_args()

    global X_train, X_val, y_train, y_val

    # Chargement des données communes
    (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    ) = get_datasets()

    print("Données communes chargées.")
    print("Train :", X_train.shape)
    print("Validation :", X_val.shape)

    # X_test et y_test ne sont volontairement pas utilisés.

    mlflow.set_tracking_uri(uri=args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    study = run_study(
        STUDY_NAME,
        objective_xgb,
        n_trials=N_TRIALS,
    )

    return study


if __name__ == "__main__":
    main()
