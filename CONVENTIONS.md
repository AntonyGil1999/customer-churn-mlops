# Conventions communes — scripts Optuna + MLflow

À respecter **à l'identique** dans les deux scripts, pour que les deux études soient comparables
dans la même interface MLflow (section 5 du TP). Un nom différent (`f1` au lieu de `f1_score`)
crée une colonne différente dans MLflow et rend la comparaison impossible.

| | Étudiant A — @yunqiii | Étudiant B — @AntonyGil1999 |
|---|---|---|
| Modèle | Random Forest | Logistic Regression |
| Script | `src/optuna_random_forest.py` | `src/optuna_logistic_regression.py` |
| Run parent MLflow | `study_RandomForest` | `study_LogisticRegression` |
| Nom de la study Optuna | `study_RandomForest` | `study_LogisticRegression` |
| Tag `model_type` | `RandomForest` | `LogisticRegression` |
| Tag `student` | `A` | `B` |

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
| `recall` | `recall_score(y_val, y_pred)` |
| `f1_score` | `f1_score(y_val, y_pred)` |
| `roc_auc` | `roc_auc_score(y_val, y_proba)` |

avec `y_pred = model.predict(X_val)` (seuil 0,5) et `y_proba = model.predict_proba(X_val)[:, 1]`.

Dans le **run parent**, après l'optimisation, enregistrer aussi :
- `best_f1_score` = `study.best_value` (métrique) ;
- les meilleurs hyperparamètres préfixés `best_` (`best_C`, `best_n_estimators`…) avec `mlflow.log_params`.

## 6. Artefacts (dans chaque run enfant)

| Élément | Nom | Fonction |
|---|---|---|
| Modèle entraîné | `model` | `mlflow.sklearn.log_model(model, name="model")` |
| Courbe ROC (validation) | `roc_curve.png` | `mlflow.log_artifact("roc_curve.png")` |
| Matrice de confusion (validation) | `confusion_matrix.png` | `mlflow.log_artifact("confusion_matrix.png")` |

Les images sont créées avec matplotlib (`RocCurveDisplay`, `ConfusionMatrixDisplay` de scikit-learn),
enregistrées dans un dossier temporaire, puis envoyées à MLflow ; fermer la figure (`plt.close()`) après chaque trial.

### Artefacts complémentaires du run parent (optionnels)

`trial_budgets.csv` et `best_f1_by_budget.png` décrivent le meilleur F1 atteint
selon le budget d'essais. Ils sont produits par le script Random Forest, mais
ne sont pas obligatoires pour les autres scripts. Leur absence dans l'étude
Logistic Regression ne gêne pas la comparaison des métriques communes.
Les deux graphiques exigés dans chaque run enfant restent `roc_curve.png`
et `confusion_matrix.png`.

## 7. Section 6 — modèle final

| Élément | Valeur |
|---|---|
| Données | `get_final_datasets()` : réentraînement sur train + validation, évaluation sur test |
| Run | `final_<model_type>` (ex. `final_LogisticRegression`) |
| Tags | `model_type` et `student` : `RandomForest` / `A`, `LogisticRegression` / `B` |
| Métriques de test | mêmes noms préfixés `test_` : `test_accuracy`, `test_precision`, `test_recall`, `test_f1_score`, `test_roc_auc` |
| Nom dans le Model Registry | `telco_churn_best_model` |

## 8. Comparer les deux études dans un même MLflow

Chacun a son propre serveur MLflow local (`mlflow.db` sur son PC) : les runs de l'un ne sont pas visibles chez l'autre.
Pour la section 5, une fois les deux Pull Requests fusionnées dans `main`, **une seule personne exécute les deux scripts**
sur sa machine. Grâce aux graines fixes (`seed=42`, `random_state=42`) et aux versions identiques,
elle obtient les mêmes résultats que ceux obtenus par chacun, cette fois réunis dans la même expérience.
