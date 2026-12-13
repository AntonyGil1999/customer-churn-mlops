# customer-churn-mlops

Prédiction du désabonnement client (*Customer Churn*) sur le dataset **Telco Customer Churn** (Kaggle), avec optimisation des hyperparamètres par **Optuna** et suivi des expériences avec **MLflow**.

Projet réalisé en binôme dans le cadre du cours *Gestion de projet IA* (Ingé3, 2026/2027).

| Étudiant | Modèle | Branche |
|---|---|---|
| Étudiant A — [@yunqiii](https://github.com/yunqiii) | Random Forest | `feat/optuna-random-forest` |
| Étudiant B — [@AntonyGil1999](https://github.com/AntonyGil1999) | Logistic Regression | `feat/optuna-logistic-regression` |
| Étudiant C — [@MyriDi](https://github.com/MyriDi) | XGBoost | `feat/optuna-xgboost` |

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

Si le port 5000 est occupe (par exemple par un service macOS), conserver la meme base locale et utiliser le port 5001 :

```bash
mlflow ui --host 127.0.0.1 --port 5001
# Dans un autre terminal, seulement pour une nouvelle optimisation :
python src/optuna_random_forest.py --n-trials 30 --tracking-uri http://127.0.0.1:5001
```

Par défaut, le serveur MLflow utilise http://127.0.0.1:5000. Si ce port est occupé, utiliser le port 5001 et préciser `--tracking-uri http://127.0.0.1:5001` pour les scripts qui proposent cette option, notamment Random Forest et l'évaluation finale. Pour consulter les essais existants, ouvrir l'adresse du serveur sans relancer l'optimisation.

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

## Analyse exploratoire

```bash
python -m ipykernel install --user --name mlflow-env --display-name "Python (mlflow-env)"
jupyter notebook notebooks/eda.ipynb
```

Exécuter les cellules et enregistrer les sorties. Le notebook utilise le module commun pour retrouver le découpage. Les comparaisons entre caractéristiques et Churn portent sur Train.

## Optimisation Random Forest

Depuis la racine du dépôt, dans un autre terminal que celui du serveur MLflow :

```bash
conda activate mlflow-env
python src/optuna_random_forest.py --n-trials 30
```

Les 30 essais maximisent le F1-score de Validation. Le nom de la study Optuna et du run parent est `study_RandomForest` ; les enfants sont `trial_0` à `trial_29`. Les conventions de métriques, tags et artéfacts sont dans [CONVENTIONS.md](CONVENTIONS.md). L'étude Optuna est en mémoire pendant l'exécution ; ses résultats et paramètres sont conservés dans MLflow et exportés dans `trials.csv`.

Chaque enfant contient `accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`, le modèle, `roc_curve.png` et `confusion_matrix.png`. Le parent contient les meilleurs paramètres préfixés `best_`, `best_f1_score`, `trials.csv`, `trial_budgets.csv`, `f1_by_trial.png` et `best_f1_by_budget.png`.

L'option `--n-trials` est réglable, mais la comparaison demandée par le TP utilise 30 essais par étudiant. Chaque lancement crée une nouvelle optimisation ; il ne reprend pas une ancienne étude.

### Résultats Random Forest sur Validation

Exécution du 1er décembre 2026 : **30 essais terminés**. Meilleur essai : **trial_12** (13e essai).

| Métrique | Valeur |
|---|---:|
| accuracy | 0.768630 |
| precision | 0.546693 |
| recall | 0.751337 |
| f1_score | 0.632883 |
| roc_auc | 0.833776 |

Paramètres : `n_estimators=157`, `max_depth=13`, `min_samples_split=9`, `min_samples_leaf=1`, `max_features="sqrt"`, `class_weight="balanced"`, `random_state=42`, `n_jobs=-1`.

Matrice de confusion sur Validation (lignes = classes réelles, colonnes = prédictions ; ordre 0, 1) : `[[802, 233], [93, 281]]`. Le rappel est de 75,13 %, avec 233 fausses alertes. Le F1 atteint son meilleur niveau au 13e essai et n'est plus amélioré jusqu'au 30e ; cela ne démontre pas qu'un budget de 13 essais serait optimal en général.

Les exports vérifiés sont dans [reports/random_forest](reports/random_forest/), dont [results_validation.json](reports/random_forest/results_validation.json). Ils concernent uniquement Validation, pas le score final sur Test.

## Comparaison des deux modèles

Après revue et fusion des deux scripts, une personne exécute les deux optimisations sur son serveur local, comme décrit dans CONVENTIONS.md. GitHub partage le code, pas les bases MLflow locales. Le choix du modèle se fait sur Validation avant toute évaluation finale sur Test.

## Reproduction et évaluation du modèle final

Le script `src/evaluate_final.py` est préparé pour Random Forest ou Logistic Regression. Il récupère les paramètres d'un run enfant terminé. Par défaut, il affiche seulement la configuration, sans charger les ensembles ni évaluer Test :

```bash
python src/evaluate_final.py --source-run-id RUN_ENFANT_CHOISI
```

Exemple de préparation pour le meilleur essai Random Forest de cette machine :

```bash
python src/evaluate_final.py --source-run-id 699cd6ce2e1740108f2d7b5f2dd03066
```

Les identifiants changent si les études sont exécutées sur un autre ordinateur : utiliser l'identifiant local du run choisi.

Uniquement après comparaison avec Logistic Regression et choix commun :

```bash
python src/evaluate_final.py --source-run-id RUN_ENFANT_CHOISI --execute-after-comparison
```

Cette commande utilise `get_final_datasets()` : le prétraitement est réajusté sur Train + Validation, puis le modèle est entraîné sur cet ensemble et évalué sur Test. Le run est `final_RandomForest` ou `final_LogisticRegression`, les métriques sont préfixées `test_`, et le registre est `telco_churn_best_model`.

Le modèle sauvegardé attend les colonnes déjà encodées et normalisées par le module commun, et non le CSV brut. Pour reproduire l'évaluation sur le dataset du TP, utiliser ce script avec le même CSV et les versions de `requirements.txt`.

**À compléter après la sélection commune :** algorithme retenu, justification, métriques Test, nom et version dans le registre. Aucun résultat Test Telco n'a été calculé pendant la préparation de cette livraison.

## Conservation des expériences

`mlflow.db`, `mlartifacts/` et le CSV sont exclus de Git. Les conserver ensemble et les sauvegarder séparément pour garder les modèles et les expériences locales. Les exports de résultats et figures dans `reports/random_forest/` peuvent être versionnés avec le code.

## Captures pour le rapport

Les captures du 13 decembre 2026 sont conservees localement dans `reports/random_forest/screenshots/`, hors du suivi Git :

- `01_experience_trials.jpg` : serveur MLflow accessible, experience et hierarchie parent/enfants (31 runs).
- `02_meilleur_essai.jpg` : metriques de trial_12, statut termine et lien au parent.
- `03_matrice_confusion.jpg` et `04_courbe_roc.jpg` : artefacts du meilleur essai.
- `05_evolution_f1.jpg` : artefacts du parent et evolution du F1 sur les 30 essais.

Les captures des deux etudes reunies, de leur comparaison et du registre final seront prises apres realisation de ces etapes. Le rapport PDF du dossier parent reste un document de travail date du 1er decembre ; ses mentions de publication devront etre actualisees lors de la finalisation commune.
