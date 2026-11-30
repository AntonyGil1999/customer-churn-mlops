# customer-churn-mlops

Prédiction du désabonnement client (*Customer Churn*) sur le dataset **Telco Customer Churn** (Kaggle), avec optimisation des hyperparamètres par **Optuna** et suivi des expériences avec **MLflow**.

Projet réalisé en binôme dans le cadre du cours *Gestion de projet IA* (Ingé3, 2026/2027).

| Étudiant | Modèle | Branche |
|---|---|---|
| Étudiant A — [@yunqiii](https://github.com/yunqiii) | Random Forest | `feat/optuna-random-forest` |
| Étudiant B — [@AntonyGil1999](https://github.com/AntonyGil1999) | Logistic Regression | `feat/optuna-logistic-regression` |

## Structure du dépôt

```
customer-churn-mlops/
├── data/          # dataset Telco (non versionné, à télécharger)
├── notebooks/     # analyse exploratoire
├── src/           # prétraitement commun et scripts d'optimisation
├── requirements.txt
└── README.md
```

## Installation

```bash
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
```

## Données

Télécharger `WA_Fn-UseC_-Telco-Customer-Churn.csv` depuis [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) et le placer dans `data/`.

Le prétraitement est commun aux deux membres du binôme : [src/data_prep.py](src/data_prep.py) (nettoyage, one-hot, normalisation, découpage stratifié 60/20/20 avec `random_state=42`).

```python
from data_prep import get_datasets, get_final_datasets
X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()          # optimisation Optuna
X_train_full, X_test, y_train_full, y_test = get_final_datasets()        # évaluation finale
```

Vérification : `python src/data_prep.py` affiche la taille des trois ensembles.

## Serveur MLflow

```bash
conda activate mlflow-env
mlflow ui --port 5000
```

Interface : http://127.0.0.1:5000

Dans le code :

```python
import mlflow
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")
```

## Workflow Git

1. Cloner le dépôt : `git clone <url-du-depot>`
2. Créer sa branche : `git checkout -b feat/optuna-<modele>`
3. Commiter régulièrement, puis pousser : `git push -u origin feat/optuna-<modele>`
4. Ouvrir une Pull Request vers `main`, la faire relire par le binôme, puis la fusionner.

## Reproduction du meilleur modèle

*À compléter après l'optimisation : modèle retenu, hyperparamètres, métriques sur le jeu de test, nom et version dans le MLflow Model Registry.*
