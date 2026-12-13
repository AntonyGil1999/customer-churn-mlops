
import os
import tempfile

import optuna
import mlflow
import mlflow.sklearn
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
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


# ==========================================
# 1. CHARGEMENT DES DONNEES
# ==========================================

(
    X_train,
    X_valid,
    X_test,
    y_train,
    y_valid,
    y_test
) = load_and_split()


# ==========================================
# 2. CONFIGURATION MLFLOW
# ==========================================

mlflow.set_tracking_uri(
    "http://127.0.0.1:5000"
)

mlflow.set_experiment(
    "Telco_Customer_Churn_Optuna"
)


# ==========================================
# 3. FONCTION OBJECTIVE
# ==========================================

def objective(trial):

    # Sélection des hyperparamètres

    
    params = {
        "C": trial.suggest_float(
            "C", 0.001, 100, log=True
    ),

        "solver": trial.suggest_categorical(
            "solver", ["liblinear", "lbfgs"]
    ),

        "class_weight": trial.suggest_categorical(
            "class_weight", [None, "balanced"]
    ),

        "max_iter": 1000
}


    # Construction du modèle

    classifier = LogisticRegression(
        **params,
        random_state=42
    )

    model = Pipeline([
        ("preprocessor", create_preprocessor(X_train)),
        ("classifier", classifier)
    ])

    # ======================================
    # 4. CHILD RUN MLFLOW
    # ======================================

    with mlflow.start_run(
        nested=True,
        run_name=f"trial_{trial.number}"
    ):

        # Entraînement

        model.fit(X_train, y_train)

        # Prédictions sur validation

        predictions = model.predict(X_valid)

        probabilities = model.predict_proba(X_valid)[:, 1]

        # Calcul des métriques

        metrics = {
            "accuracy": accuracy_score(
                y_valid, predictions
            ),

            "precision": precision_score(
                y_valid, predictions,
                zero_division=0
            ),

            "recall": recall_score(
                y_valid, predictions,
                zero_division=0
            ),

            "f1_score": f1_score(
                y_valid, predictions
            ),

            "roc_auc": roc_auc_score(
                y_valid, probabilities
            )
        }

        # Enregistrement des paramètres et métriques

        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        # ==================================
        # 5. MATRICE DE CONFUSION ET ROC
        # ==================================

        with tempfile.TemporaryDirectory() as temp_dir:

            # Matrice de confusion

            cm = confusion_matrix(
                y_valid, predictions
            )

            ConfusionMatrixDisplay(
                confusion_matrix=cm
            ).plot()

            cm_path = os.path.join(
                temp_dir, "confusion_matrix.png"
            )

            plt.savefig(cm_path, bbox_inches="tight")
            plt.close()

            mlflow.log_artifact(cm_path)

            # Courbe ROC

            RocCurveDisplay.from_predictions(
                y_valid, probabilities
            )

            roc_path = os.path.join(
                temp_dir, "roc_curve.png"
            )

            plt.savefig(roc_path, bbox_inches="tight")
            plt.close()

            mlflow.log_artifact(roc_path)

        # ==================================
        # 6. ENREGISTREMENT DU MODELE
        # ==================================

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            serialization_format="pickle"
        )

        print(
            f"Trial {trial.number} - "
            f"F1-score : {metrics['f1_score']:.4f}"
        )

        # Optuna cherche à maximiser cette valeur

        return metrics["f1_score"]


# ==========================================
# 7. PARENT RUN ET ETUDE OPTUNA
# ==========================================

with mlflow.start_run(
    run_name="study_LogisticRegression"
):

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("n_trials", 30)

    study = optuna.create_study(
        direction="maximize",
        study_name="LogisticRegression_Optimization"
    )

    study.optimize(
        objective,
        n_trials=30
    )

    # Affichage des meilleurs résultats

    print("\n===== RESULTATS LOGISTIC REGRESSION =====")

    print("Meilleurs paramètres :")
    print(study.best_params)

    print("Meilleur F1-score :")
    print(study.best_value)

    # Enregistrement du meilleur résultat dans le Parent Run

    mlflow.log_params({
        f"best_{key}": value
        for key, value in study.best_params.items()
    })

    mlflow.log_metric(
        "best_f1_score",
        study.best_value
    )

print("\nOptimisation Logistic Regression terminée !")
