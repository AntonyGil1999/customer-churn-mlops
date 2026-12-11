# Journal de bord — customer-churn-mlops

Suivi du TP MLOps : ce qui a été fait, les décisions prises et leur justification.
À mettre à jour par chacun au fil du travail (ajouter les nouvelles entrées en bas de la section concernée).

| | Modèle | Branche |
|---|---|---|
| Étudiant A — @yunqiii | Random Forest | `feat/optuna-random-forest` |
| Étudiant B — @AntonyGil1999 | Logistic Regression | `feat/optuna-logistic-regression` |

---

## Avancement

| Section du TP | État |
|---|---|
| III. Installation MLflow / Optuna | ✅ Fait (les deux, versions identiques vérifiées) |
| 1.1 Création du dépôt (README, requirements, .gitignore, collaboratrice) | ✅ Fait |
| 1.2 Organisation : une branche par modèle | ✅ Fait |
| 1.3.a Cloner le dépôt | ✅ A · ✅ B |
| 1.3.b Créer sa branche | ✅ A · ✅ B |
| 1.3.c–e Modifications, 3 commits significatifs, push | 🟡 A : 2 commits · 🟡 B : EDA commitée, script à venir |
| 1.3.f–h Pull Request, revue de code, fusion | ⬜ |
| 2. Préparation des données — prétraitement commun | ✅ Fait (`src/data_prep.py`) |
| 2. Préparation des données — analyse exploratoire (train uniquement) | ✅ A (`notebooks/eda.ipynb`) · ✅ B (`notebooks/eda_logistic_regression.ipynb`) |
| 3. Configuration MLflow dans le code | ✅ A · ✅ B |
| 4. Optimisation Optuna (30 trials, parent/child runs) | ✅ A (script écrit) · ✅ B (étude lancée sur le serveur : 31 runs, F1 0,6314) |
| 5. Analyse et comparaison dans MLflow | ⬜ |
| 6. Modèle final : réentraînement, test, Model Registry | ⬜ |
| 7. README final (serveur MLflow + reproduction) | ⬜ |
| 8. Rapport de synthèse | ⬜ |

---

## Journal

### 2026-11-30 — Mise en place

- Création du dépôt GitHub public `AntonyGil1999/customer-churn-mlops`, branche par défaut `main`.
- @yunqiii ajoutée comme collaboratrice (droits d'écriture), invitation acceptée.
- Création de l'environnement conda `mlflow-env` (Python 3.12) et installation des dépendances ; versions fixées dans `requirements.txt`.
- Environnements comparés : versions identiques chez les deux membres (Python 3.12.16, mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2, jupyter 1.1.1).
- Serveur MLflow lancé et testé sur http://127.0.0.1:5000.
- Ajout du prétraitement commun `src/data_prep.py` sur `main`, testé sur le vrai dataset.
- Vérification croisée (Windows / macOS) : même découpage 4 225 / 1 409 / 1 409, 30 features, 26,5 % de churn dans chaque ensemble.
- Conventions communes des scripts Optuna + MLflow fixées dans `CONVENTIONS.md`, avant le début des scripts.
- B : branche `feat/optuna-logistic-regression` créée et poussée ; première version de l'analyse exploratoire et aide-mémoire `COMMANDES.md`.

### 2026-12-01 — Random Forest (A)

- A : branche `feat/optuna-random-forest`, analyse exploratoire `notebooks/eda.ipynb` (sur le train uniquement, avec vérification que train / validation / test ne partagent aucun client).
- A : script `src/optuna_random_forest.py`, conforme aux conventions, avec en plus dans le run parent `trials.csv`, `f1_by_trial.png`, le tag `best_child_run_id` et le paramètre `n_trials`.

### 2026-12-11 — Analyse exploratoire (B)

- B : notebook renommé en `notebooks/eda_logistic_regression.ipynb`, car les deux branches contenaient un fichier au même chemin `notebooks/eda.ipynb`. Fusion des deux branches simulée (`git merge-tree`) : aucun conflit.
- B : script `src/optuna_logistic_regression.py`, **étape 1** : configuration MLflow (section 3) et fonction objective `objective_lr` (section 4.1) : `C` (0,001 à 100, échelle log), `solver`, `class_weight`, `max_iter=1000`, `random_state=42` ; entraînement sur le train, prédiction sur la validation, 5 métriques, renvoi du F1. Test hors MLflow : 30 essais en 1 s, aucun avertissement, résultats reproductibles (même F1 à chaque relance). Aperçu : meilleur F1 de validation 0,631 (`C` ≈ 0,018, `lbfgs`, `balanced`), pire 0,288.
- B : script, **étape 2** : un **run enfant** MLflow par essai (`nested=True`, `trial_<numéro>`, tags `model_type` / `student`) avec `log_params` (dont `penalty=l2`), `log_metrics` (5 métriques), `mlflow.sklearn.log_model(name="model", input_example=...)`, et `roc_curve.png` / `confusion_matrix.png` en artéfacts (`log_artifact`). `run_id` et `model_uri` stockés dans l'essai Optuna (`user_attrs`). Testé dans une base MLflow temporaire : 3 runs enfants rattachés au parent, tout est enregistré, modèle rechargé avec succès.
- B : script, **étape 3** : fonction `run_study` = **run parent** `study_LogisticRegression` (section 4.3) contenant la study Optuna (`maximize`, 30 trials, `TPESampler(seed=42)`). Le parent enregistre `n_trials`, les meilleurs hyperparamètres (`best_*`), `best_f1_score`, le tag `best_child_run_id`, `trials.csv` et `f1_by_trial.png` (F1 de chaque essai + meilleur F1 jusque-là), comme le script de A. Testé dans une base temporaire : 1 parent + 30 enfants rattachés, meilleur essai `trial_21` (F1 = 0,6314), environ 3 min.
- B : analyse exploratoire refaite **sur le train uniquement**, dans l'ordre de la section 2 du TP : structure du fichier → découpage → valeurs manquantes → cible → variables numériques → variables catégorielles → encodage, normalisation et vérification. Questions-réponses et conclusions rédigées sur le train (4 225 clients).

### 2026-12-12 — Étude Logistic Regression sur le serveur MLflow (B)

- B : `python src/optuna_logistic_regression.py` lancé une fois sur le serveur `http://127.0.0.1:5000`. Expérience `Telco_Customer_Churn_Optuna` : **31 runs** (1 parent `study_LogisticRegression` + 30 enfants `trial_0` à `trial_29`).
- Meilleur essai : **`trial_21`, F1 de validation = 0,6314** (`C` ≈ 0,0175, `lbfgs`, `balanced`), identique aux tests précédents → reproductibilité confirmée (graines fixes).
- Lecture des 30 essais : `class_weight="balanced"` donne systématiquement un meilleur F1 (≈ 0,62–0,63) que `None` (0,29 à 0,59) ; sans pondération, un `C` très petit fait chuter le F1 (0,29 avec `C` ≈ 0,0014), car le modèle trop régularisé prédit presque toujours « pas de churn ». Le solveur a peu d'influence.
- Durée totale 13 min au lieu d'environ 3 : quelques essais ont attendu environ 2 min chacun (délai de communication avec le serveur local), sans effet sur les résultats.

---

## Décisions

### Organisation Git

- **Dépôt public** : le correcteur peut consulter le lien du rapport sans invitation.
- **Branche `main` commune** : personne ne commite directement dessus pour le travail de modélisation ; tout passe par une Pull Request relue par le binôme. Seul le socle commun (README, requirements, prétraitement, conventions, ce journal) a été posé directement sur `main`, avant le travail sur les branches.
- **Une branche par modèle**, nommée `feat/optuna-<modèle>` comme dans l'énoncé.
- **Mise à jour des branches** : quand `main` change, chacun fait `git checkout main && git pull`, puis `git checkout <sa-branche> && git merge main`.
- **Fichiers personnels aux noms distincts** : deux fichiers au même chemin sur deux branches provoquent un conflit à la fusion, et l'un des deux contenus serait perdu. D'où `eda.ipynb` (A) et `eda_logistic_regression.ipynb` (B).
- **Non versionnés** (`.gitignore`) : le dataset (`data/`), les runs MLflow (`mlruns/`, `mlartifacts/`, `mlflow.db`), les PDF du cours.

### Environnement

- **conda + Python 3.12**, comme demandé dans l'énoncé.
- **Versions fixées** dans `requirements.txt` (mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5…) : garantit des résultats identiques chez les deux membres et la reproductibilité du meilleur modèle.

### Préparation des données (`src/data_prep.py`)

- **Prétraitement unique et partagé** : l'énoncé impose le même découpage et les mêmes règles pour les deux membres ; un seul module évite toute divergence.
- **`customerID` supprimé** : identifiant sans valeur prédictive.
- **`TotalCharges` → numérique, valeurs vides remplacées par 0** : les lignes concernées ont toutes `tenure = 0` (clients pas encore facturés), 0 est donc la valeur logique plutôt qu'une suppression ou une moyenne. C'est une **règle métier**, pas une valeur apprise sur les données : elle s'applique aux trois ensembles sans fuite d'information.
- **Cible `Churn`** : Yes → 1, No → 0.
- **Variables catégorielles en one-hot avec `drop_first=True`** : évite la colinéarité parfaite entre colonnes, utile pour la Logistic Regression, sans gêner la Random Forest.
- **Normalisation (`StandardScaler`) de `tenure`, `MonthlyCharges`, `TotalCharges`** uniquement ; `SeniorCitizen` est déjà binaire. Le scaler est ajusté **sur le train seulement** pour éviter toute fuite d'information depuis la validation ou le test.
- **Découpage stratifié 60 / 20 / 20 (train / validation / test), `random_state=42`** :
  - trois ensembles car Optuna sélectionne sur la validation (score optimiste) et l'énoncé exige un test jamais vu pendant l'optimisation ;
  - 20 % = 1 409 clients, dont environ 374 qui partent : assez de positifs pour un F1 / recall stable ;
  - stratification : 26,5 % de churn conservé dans chaque ensemble.
- **Évaluation finale** (`get_final_datasets()`) : train + validation fusionnés pour le réentraînement, même ensemble de test.

### Analyse exploratoire

- **Une analyse par membre**, chacun sur sa partie (demande de l'enseignante), à partir du même prétraitement commun.
- **Découpage avant toute exploration, analyse sur le train uniquement** : le test doit rester « jamais vu » jusqu'à l'évaluation finale. Si on l'explore, nos choix de prétraitement, de variables ou d'hyperparamètres peuvent être influencés par lui (*data snooping*) et le score final devient trop optimiste. Seule la structure du fichier (colonnes, types) est regardée avant le découpage.
- **Constats clés (train, EDA de B)** : 7 `TotalCharges` vides, toutes avec `tenure = 0` ; aucun doublon ; cible déséquilibrée (26,5 % de churn) → F1-score plutôt que l'accuracy ; facteurs les plus liés au churn : contrat sans engagement (43,1 %), faible ancienneté (médiane 10 mois contre 37), fibre optique (42,3 %), chèque électronique (45,6 %), absence de sécurité en ligne ou de support technique (≈ 42 %) ; `gender`, `PhoneService`, `MultipleLines` n'apportent presque rien. Ce sont des associations, pas des causalités.

### Scripts Optuna + MLflow

- **Conventions communes** fixées avant le début des scripts : voir [CONVENTIONS.md](CONVENTIONS.md) (noms des runs, métriques `accuracy` / `precision` / `recall` / `f1_score` / `roc_auc`, artefacts `roc_curve.png` / `confusion_matrix.png` / `model`, graines `seed=42`). Des noms identiques sont indispensables pour comparer les deux études dans MLflow.
- **`penalty` n'est pas passé à `LogisticRegression`** : obsolète en scikit-learn 1.9 (L2 appliquée par défaut, même F1 vérifié), mais il reste enregistré dans MLflow pour documenter le choix demandé par le TP.
- **`C` cherché sur une échelle logarithmique** (`log=True`) : l'intervalle 0,001 à 100 couvre 5 ordres de grandeur. Un tirage uniforme placerait presque tous les essais entre 10 et 100, et n'explorerait quasiment jamais les petites valeurs (forte régularisation).
- **Comparaison** : chacun a son propre serveur MLflow local ; après fusion des deux PR, une seule personne exécutera les deux scripts pour réunir les deux études dans la même interface (résultats identiques grâce aux graines fixes).

---

## Prochaines étapes

- [ ] Ajouter dans `CONVENTIONS.md` les éléments du run parent introduits par A (`trials.csv`, `f1_by_trial.png`, `best_child_run_id`, `n_trials`) — déjà repris dans le script de B.
- [x] B : script `src/optuna_logistic_regression.py`, même structure que celui de A.
- [x] B : lancer les 30 trials sur le serveur MLflow.
- [ ] B : faire les captures d'écran pour le rapport (run parent, enfants, artéfacts).
- [ ] Ouvrir les deux Pull Requests, revue croisée, fusion dans `main`.
- [ ] Section 5 : exécuter les deux scripts sur une même machine et comparer dans MLflow.
