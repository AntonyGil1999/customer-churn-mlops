# customer-churn-mlops

Prédiction du désabonnement client (*Customer Churn*) sur le dataset **Telco Customer Churn** (Kaggle), avec optimisation des hyperparamètres par **Optuna** et suivi des expériences avec **MLflow**.

Projet réalisé en équipe dans le cadre du cours *Gestion de projet IA* (Ingé3, 2026/2027).

| Étudiant | Modèle | Branche |
|---|---|---|
| Étudiant A — [@yunqiii](https://github.com/yunqiii) | Random Forest | `feat/optuna-random-forest` |
| Étudiant B — [@AntonyGil1999](https://github.com/AntonyGil1999) | Logistic Regression | `feat/optuna-logistic-regression` |
| Étudiante C — [@MyriDi](https://github.com/MyriDi) | XGBoost | `feat/optuna-xgboost` |

**Modèle retenu : Random Forest** (`trial_12`, F1 de validation 0,6329). Voir [Comparaison des modèles](#comparaison-des-modèles) et [Reproduction du meilleur modèle](#reproduction-du-meilleur-modèle).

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

Le prétraitement est commun à tous les membres de l'équipe : [src/data_prep.py](src/data_prep.py) (nettoyage, one-hot, normalisation, découpage stratifié 60/20/20 avec `random_state=42`).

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
4. Ouvrir une Pull Request vers `main`, la faire relire par un autre membre de l'équipe, puis la fusionner (jamais sa propre PR sans revue).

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

## Optimisation Logistic Regression

```bash
conda activate mlflow-env
python src/optuna_logistic_regression.py
```

Même organisation que Random Forest : run parent `study_LogisticRegression`, 30 enfants `trial_0` à `trial_29`, mêmes métriques et artéfacts (voir [CONVENTIONS.md](CONVENTIONS.md)). Hyperparamètres : `C` (0,001 à 100, échelle logarithmique), `solver` (`lbfgs`, `liblinear`), `class_weight` (`None`, `balanced`), `max_iter=1000`. Le serveur utilisé est `http://127.0.0.1:5000` (constante `TRACKING_URI` en haut du script).

### Résultats Logistic Regression sur Validation

Meilleur essai : **trial_21**, `C` ≈ 0,0175, `solver="lbfgs"`, `class_weight="balanced"`.

| Métrique | Valeur |
|---|---:|
| accuracy | 0.758 |
| precision | 0.530 |
| recall | 0.781 |
| f1_score | 0.6314 |
| roc_auc | 0.835 |

Résultat identique à chaque relance (graines fixes : `random_state=42`, `TPESampler(seed=42)`).

## Optimisation XGBoost

```bash
conda activate mlflow-env
python src/optuna_xgboost.py          # ajouter --tracking-uri http://127.0.0.1:5001 si besoin
```

Même organisation que les deux autres modèles : run parent `study_XGBoost`, 30 enfants `trial_0` à `trial_29`, tags `model_type=XGBoost` et `student=C`, mêmes métriques et artéfacts ; le modèle est enregistré avec `mlflow.xgboost.log_model`. Hyperparamètres : `n_estimators` (50 à 300), `max_depth` (2 à 10), `learning_rate` (0,01 à 0,3, échelle logarithmique), `subsample` et `colsample_bytree` (0,6 à 1,0), `min_child_weight` (1 à 10) ; voir [CONVENTIONS.md](CONVENTIONS.md).

Meilleur essai de la première étude : **trial_10** (F1 de validation 0,6108), avec `n_estimators=112`, `max_depth=5`, `learning_rate≈0,0506`, `subsample≈0,767`, `colsample_bytree≈0,700`, `min_child_weight=7`.

## Comparaison des modèles

Le choix se fait sur le **F1-score de Validation** (classe « churn » minoritaire, 26,5 %), avant toute évaluation sur Test. GitHub partage le code, pas les bases MLflow locales : les études Random Forest et Logistic Regression ont été réunies dans une même interface MLflow en relançant les scripts sur un seul serveur (voir [CONVENTIONS.md](CONVENTIONS.md), section 8).

| Modèle | Meilleur essai | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| **Random Forest** | `trial_12` | 0.769 | 0.547 | 0.751 | **0.6329** | 0.834 |
| Logistic Regression | `trial_21` | 0.758 | 0.530 | 0.781 | 0.6314 | 0.835 |
| XGBoost | `trial_10` | 0.816 | 0.694 | 0.546 | 0.6108 | 0.859 |

La Random Forest est retenue. Son F1 est très proche de celui de la Logistic Regression ; XGBoost a la meilleure accuracy et le meilleur ROC-AUC, mais un recall plus faible : il manque davantage de clients qui partent.

Les chiffres XGBoost proviennent d'une première étude faite avec un prétraitement et un découpage différents de `src/data_prep.py` ; ils sont donc indicatifs. Le script a depuis été mis aux conventions (`src/optuna_xgboost.py`, voir ci-dessous), mais l'étude n'a pas été relancée avec lui.

## Reproduction du meilleur modèle

Procédure complète, depuis un clone du dépôt, pour reproduire l'évaluation finale de la Random Forest.

**1. Installer l'environnement et les données** (voir [Installation](#installation) et [Données](#données)) :

```bash
git clone https://github.com/AntonyGil1999/customer-churn-mlops.git
cd customer-churn-mlops
conda create -n mlflow-env python=3.12
conda activate mlflow-env
pip install -r requirements.txt
# placer WA_Fn-UseC_-Telco-Customer-Churn.csv dans data/
python src/data_prep.py      # vérifie le découpage 4 225 / 1 409 / 1 409
```

**2. Lancer le serveur MLflow** dans un premier terminal, depuis la racine du dépôt (la base `mlflow.db` et le dossier `mlartifacts/` y sont créés) :

```bash
conda activate mlflow-env
mlflow ui --port 5000        # ou --host 127.0.0.1 --port 5001 si le port 5000 est occupé
```

**3. Lancer l'optimisation** dans un second terminal :

```bash
conda activate mlflow-env
python src/optuna_random_forest.py --n-trials 30          # ajouter --tracking-uri http://127.0.0.1:5001 si besoin
```

**4. Choisir le run** : dans l'interface MLflow, expérience `Telco_Customer_Churn_Optuna`, ouvrir le run parent `study_RandomForest`. Le tag `best_child_run_id` donne l'identifiant du meilleur enfant (`trial_12` dans notre étude). Les identifiants sont propres à chaque base MLflow : utiliser celui de sa propre machine.

**5. Vérifier la configuration** sans toucher à Test :

```bash
python src/evaluate_final.py --source-run-id <best_child_run_id>
```

**6. Évaluer sur Test et enregistrer le modèle** :

```bash
python src/evaluate_final.py --source-run-id <best_child_run_id> --execute-after-comparison
```

Cette commande utilise `get_final_datasets()` : le prétraitement est réajusté sur Train + Validation, le modèle est entraîné sur cet ensemble avec les hyperparamètres du run choisi, puis évalué une seule fois sur Test. Elle crée le run `final_RandomForest` (tags `model_type`, `student`, `phase=final_test`, `source_validation_run_id`), enregistre les métriques `test_*`, le modèle, `roc_curve.png`, `confusion_matrix.png` et `results_final.json`, puis inscrit le modèle dans le **Model Registry** sous le nom `telco_churn_best_model`.

Le modèle sauvegardé attend les colonnes déjà encodées et normalisées par `src/data_prep.py`, et non le CSV brut.

La Random Forest peut donner un résultat très légèrement différent d'un système d'exploitation à l'autre malgré `random_state=42` (F1 de validation 0,6329 sur macOS, 0,6300 sur Windows). Les chiffres de référence sont ceux de l'étude d'origine (macOS).

### Résultats sur Test

Random Forest (`trial_12`) réentraînée sur Train + Validation (5 634 clients), puis évaluée une seule fois sur Test (1 409 clients jamais vus pendant l'optimisation) :

| Métrique | Validation (`trial_12`) | Test (`final_RandomForest`) |
|---|---:|---:|
| accuracy | 0.7686 | 0.7580 |
| precision | 0.5467 | 0.5312 |
| recall | 0.7513 | 0.7513 |
| f1_score | 0.6329 | 0.6224 |
| roc_auc | 0.8338 | 0.8401 |

Le F1 de test est légèrement inférieur à celui de validation (environ −0,01). C'est attendu : le meilleur essai a été choisi sur la validation, ce qui rend ce score un peu optimiste, alors que le test n'a servi qu'après le choix. L'écart faible montre que le modèle généralise bien à de nouveaux clients.

- Run final : `final_RandomForest` (tag `source_validation_run_id` = run source), dans la base MLflow de A.
- Run source : `trial_12`, identifiant `699cd6ce2e1740108f2d7b5f2dd03066` (base MLflow de A).
- Model Registry : `telco_churn_best_model` (onglet *Models* de l'interface MLflow) ; la version et l'identifiant du run final sont aussi dans l'artéfact `results_final.json` du run final.

## Conservation des expériences

`mlflow.db`, `mlartifacts/` et le CSV sont exclus de Git. Les conserver ensemble et les sauvegarder séparément pour garder les modèles et les expériences locales. Les exports de résultats et figures dans `reports/random_forest/` peuvent être versionnés avec le code.

## Captures pour le rapport

Les captures du 13 decembre 2026 sont conservees localement dans `reports/random_forest/screenshots/`, hors du suivi Git :

- `01_experience_trials.jpg` : serveur MLflow accessible, experience et hierarchie parent/enfants (31 runs).
- `02_meilleur_essai.jpg` : metriques de trial_12, statut termine et lien au parent.
- `03_matrice_confusion.jpg` et `04_courbe_roc.jpg` : artefacts du meilleur essai.
- `05_evolution_f1.jpg` : artefacts du parent et evolution du F1 sur les 30 essais.

Les captures des études réunies, de leur comparaison, du run final et du Model Registry figurent dans le rapport de synthèse, qui n'est pas versionné dans ce dépôt.
