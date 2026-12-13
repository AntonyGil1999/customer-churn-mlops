# Conventions communes — scripts Optuna + MLflow

À respecter **à l'identique** dans les deux scripts, pour que les deux études soient comparables
dans la même interface MLflow (section 5 du TP). Un nom différent (`f1` au lieu de `f1_score`)
crée une colonne différente dans MLflow et rend la comparaison impossible.

| | Étudiant A — @yunqiii | Étudiant B — @AntonyGil1999 | Étudiante C — @MyriDi |
|---|---|---|---|
| Modèle | Random Forest | Logistic Regression | XGBoost |
| Script | `src/optuna_random_forest.py` | `src/optuna_logistic_regression.py` | `src/optuna_xgboost.py` |
| Run parent MLflow | `study_RandomForest` | `study_LogisticRegression` | `study_XGBoost` |
| Nom de la study Optuna | `study_RandomForest` | `study_LogisticRegression` | `study_XGBoost` |
| Tag `model_type` | `RandomForest` | `LogisticRegression` | `XGBoost` |
| Tag `student` | `A` | `B` | `C` |

---

## 1. MLflow

| Élément | Valeur |
|---|---|
| Tracking URI | `http://127.0.0.1:5000` |
| Expérience | `Telco_Customer_Churn_Optuna` |
| Run enfant (un par trial) | `trial_<numéro>` → `trial_0`, `trial_1`, … `trial_29` |

```python
mlflow.set_tracking_uri(uri="http://127.0.0.1:5000")
mlflow.set_experiment("Telco_Customer_Churn_Optuna")
```

## 2. Optuna

| Élément | Valeur |
|---|---|
| Direction | `maximize` |
| Nombre de trials | `30` |
| Valeur renvoyée par `objective(trial)` | le F1-score sur la **validation** |
| Sampler | `optuna.samplers.TPESampler(seed=42)` (résultats reproductibles) |

```python
study = optuna.create_study(
    study_name="study_RandomForest",          # ou "study_LogisticRegression"
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42),
)
study.optimize(objective, n_trials=30)
```

## 3. Données

Toujours via le module commun, jamais de prétraitement dans le script :

```python
from data_prep import get_datasets
X_train, X_val, X_test, y_train, y_val, y_test = get_datasets()
```

Pendant l'optimisation : entraînement sur **train**, évaluation sur **validation**. Le **test** n'est pas utilisé avant la section 6.

## 4. Hyperparamètres (noms = arguments scikit-learn)

Les paramètres sont enregistrés avec `mlflow.log_params(params)`, où `params` est un dictionnaire
dont les clés sont **les noms exacts des arguments scikit-learn**, et qui contient aussi les valeurs fixes.

**Random Forest** (`RandomForestClassifier`)

| Clé | Valeurs |
|---|---|
| `n_estimators` | entier, 50 à 300 |
| `max_depth` | entier, 3 à 20 |
| `min_samples_split` | entier, 2 à 20 |
| `min_samples_leaf` | entier, 1 à 10 |
| `max_features` | `"sqrt"`, `"log2"` |
| `class_weight` | `None`, `"balanced"` |
| `random_state` | `42` (fixe) |

**Logistic Regression** (`LogisticRegression`)

| Clé | Valeurs |
|---|---|
| `C` | réel, 0.001 à 100, **échelle logarithmique** (`log=True`) |
| `solver` | `"liblinear"`, `"lbfgs"` |
| `penalty` | `"l2"` (fixe) |
| `class_weight` | `None`, `"balanced"` |
| `max_iter` | `1000` (fixe) |
| `random_state` | `42` (fixe) |

**XGBoost** (`XGBClassifier`)

| Clé | Valeurs |
|---|---|
| `n_estimators` | entier, 50 à 300 |
| `max_depth` | entier, 2 à 10 |
| `learning_rate` | réel, 0.01 à 0.3, **échelle logarithmique** (`log=True`) |
| `subsample` | réel, 0.6 à 1.0 |
| `colsample_bytree` | réel, 0.6 à 1.0 |
| `min_child_weight` | entier, 1 à 10 |
| `objective` | `"binary:logistic"` (fixe) |
| `eval_metric` | `"logloss"` (fixe) |
| `random_state` | `42` (fixe) |
| `n_jobs` | `2` (fixe) |
| `tree_method` | `"hist"` (fixe) |


> ⚠️ **`penalty` dans scikit-learn 1.9** : l'argument `penalty` est obsolète depuis la version 1.8
> (avertissement `FutureWarning`, suppression prévue en 1.10). La pénalité L2 est appliquée **par défaut**
> (`l1_ratio=0`). On **ne passe donc pas** `penalty` à `LogisticRegression(...)`, mais on garde
> `"penalty": "l2"` dans le dictionnaire `params` enregistré dans MLflow, pour documenter le choix demandé par le TP.
> Vérifié : même F1-score avec ou sans l'argument.

## 5. Métriques

Calculées sur la **validation**, enregistrées avec `mlflow.log_metrics(metriques)` sous **ces noms exacts** :

| Clé | Calcul |
|---|---|
| `accuracy` | `accuracy_score(y_val, y_pred)` |
| `precision` | `precision_score(y_val, y_pred, zero_division=0)` |
| `recall` | `recall_score(y_val, y_pred, zero_division=0)` |
| `f1_score` | `f1_score(y_val, y_pred, zero_division=0)` |
| `roc_auc` | `roc_auc_score(y_val, y_proba)` |

avec `y_pred = model.predict(X_val)` (seuil 0,5) et `y_proba = model.predict_proba(X_val)[:, 1]`.

Dans le **run parent**, voir la section 6 bis.

## 6. Artefacts (dans chaque run enfant)

| Élément | Nom | Fonction |
|---|---|---|
| Modèle entraîné | `model` | `mlflow.sklearn.log_model(model, name="model")` |
| Courbe ROC (validation) | `roc_curve.png` | `mlflow.log_artifact("roc_curve.png")` |
| Matrice de confusion (validation) | `confusion_matrix.png` | `mlflow.log_artifact("confusion_matrix.png")` |

Pour XGBoost, le modèle est enregistré avec `mlflow.xgboost.log_model(model, name="model")` au lieu de `mlflow.sklearn.log_model`. Les noms des artefacts graphiques restent identiques pour les trois modèles.

Les images sont créées avec matplotlib (`RocCurveDisplay`, `ConfusionMatrixDisplay` de scikit-learn),
enregistrées dans un dossier temporaire, puis envoyées à MLflow ; fermer la figure (`plt.close()`) après chaque trial.

## 6 bis. Contenu du run parent (`study_<Modèle>`)

Ajouté le 13/12 à partir des scripts des deux membres, qui l'appliquent déjà.

| Élément | Type MLflow | Contenu |
|---|---|---|
| `model_type`, `student` | tags | comme les runs enfants |
| `n_trials` | paramètre | nombre d'essais (30 pour le TP) |
| `best_<hyperparamètre>` | paramètres | meilleurs hyperparamètres, valeurs fixes comprises (`best_C`, `best_n_estimators`, `best_random_state`…) |
| `best_f1_score` | métrique | `study.best_value` (F1 de validation du meilleur essai) |
| `best_child_run_id` | tag | identifiant MLflow du meilleur run enfant (`study.best_trial.user_attrs["run_id"]`) |
| `trials.csv` | artefact | `study.trials_dataframe()` : tous les essais |
| `f1_by_trial.png` | artefact | F1 de validation de chaque essai (section 5.d du TP) |
| `trial_budgets.csv`, `best_f1_by_budget.png` | artefacts **optionnels** | meilleur F1 selon le nombre d'essais (présents pour Random Forest seulement) |

Chaque essai stocke aussi `run_id` et `model_uri` dans `trial.set_user_attr(...)`, pour relier Optuna et MLflow.

## 7. Section 6 — modèle final

| Élément | Valeur |
|---|---|
| Données | `get_final_datasets()` : réentraînement sur train + validation, évaluation sur test |
| Run | `final_<model_type>` (ex. `final_LogisticRegression`, `final_XGBoost`) |
| Tags | `model_type` et `student` : `RandomForest` / `A`, `LogisticRegression` / `B`, `XGBoost` / `C` |
| Métriques de test | mêmes noms préfixés `test_` : `test_accuracy`, `test_precision`, `test_recall`, `test_f1_score`, `test_roc_auc` |
| Tags | `model_type`, `student` (comme les autres runs) |
| Nom dans le Model Registry | `telco_churn_best_model` |
| Script | `src/evaluate_final.py --source-run-id <run enfant choisi>`, puis `--execute-after-comparison` après le choix commun |

## 8. Comparer les deux études dans un même MLflow

Chacun a son propre serveur MLflow local (`mlflow.db` sur son PC) : les runs de l'un ne sont pas visibles chez l'autre.
Pour la section 5, une fois les deux Pull Requests fusionnées dans `main`, **une seule personne exécute les deux scripts**
sur sa machine. Grâce aux graines fixes (`seed=42`, `random_state=42`) et aux versions identiques,
elle obtient les mêmes résultats que ceux obtenus par chacun, cette fois réunis dans la même expérience.

**Décision du 13/12** : la réunion se fait sur la machine de B, où l'étude `study_LogisticRegression` existe déjà (31 runs) : on y lance **seulement** `python src/optuna_random_forest.py`, sur le port 5000. Relancer le script LR créerait un doublon.
