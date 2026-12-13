# Journal de bord — customer-churn-mlops

Suivi du TP MLOps : ce qui a été fait, les décisions prises et leur justification.
À mettre à jour par chacun au fil du travail (ajouter les nouvelles entrées en bas de la section concernée).

| | Modèle | Branche |
|---|---|---|
| Étudiant A — @yunqiii | Random Forest | `feat/optuna-random-forest` |
| Étudiant B — @AntonyGil1999 | Logistic Regression | `feat/optuna-logistic-regression` |
| Étudiante C — @MyriDi (arrivée le 13/12) | XGBoost | `feat/optuna-xgboost` |

---

## Avancement

| Section du TP | État |
|---|---|
| III. Installation MLflow / Optuna | ✅ Fait (les deux, versions identiques vérifiées) |
| 1.1 Création du dépôt (README, requirements, .gitignore, collaboratrice) | ✅ Fait |
| 1.2 Organisation : une branche par modèle | ✅ Fait |
| 1.3.a Cloner le dépôt | ✅ A · ✅ B |
| 1.3.b Créer sa branche | ✅ A · ✅ B |
| 1.3.c–e Modifications, 3 commits significatifs, push | ✅ A : 7 commits (EDA, optimisation, préparation finale, résultats, documentation) · ✅ B : 8 commits (EDA, script en 3 étapes, résultats) |
| 1.3.f–h Pull Request, revue de code, fusion | ✅ PR #1 (A) relue par B → corrections PR #3 · ✅ PR #2 (B) relue par A → corrections PR #4 · ✅ PR #6 (B) fusionnée par A · ⚠️ PR #5 et #7 (C) fusionnées sans revue |
| 2. Préparation des données — prétraitement commun | ✅ Fait (`src/data_prep.py`) |
| 2. Préparation des données — analyse exploratoire (train uniquement) | ✅ A (`notebooks/eda.ipynb`) · ✅ B (`notebooks/eda_logistic_regression.ipynb`) |
| 3. Configuration MLflow dans le code | ✅ A · ✅ B |
| 4. Optimisation Optuna (30 trials, parent/child runs) | ✅ A : 30 essais, meilleur `trial_12`, F1 0,6329 · ✅ B : 31 runs sur le serveur, meilleur `trial_21`, F1 0,6314 · 🟡 C : XGBoost, meilleur `trial_10`, F1 0,6108 (script mis aux conventions par la PR #7, étude non relancée) |
| 5. Analyse et comparaison dans MLflow | ✅ RF et LR réunies sur le serveur de B (62 runs) ; comparaison faite dans le rapport ; **Random Forest retenue** |
| 6. Modèle final : réentraînement, test, Model Registry | ✅ A : `final_RandomForest`, F1 de test 0,6224 ; modèle enregistré dans `telco_churn_best_model` |
| 7. README final (serveur MLflow + reproduction) | ✅ Procédure de reproduction et résultats de test |
| 8. Rapport de synthèse | ✅ Parties A, B et C, comparaison (12), conclusion (13), modèle final et Registry (14) |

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
- A : exécution des 30 essais, regroupés sous le parent `study_RandomForest`. Meilleur enfant : **`trial_12`, F1 de validation = 0,632883** ; accuracy 0,768630, precision 0,546693, recall 0,751337, ROC-AUC 0,833776. Matrice de confusion (validation) : 802 VN, 233 FP, 93 FN, 281 VP.
- A : vérification des sauvegardes (30 jeux de paramètres et métriques, 30 modèles, 30 courbes ROC, 30 matrices de confusion) ; exports copiés dans `reports/random_forest/` (validation uniquement).
- A : `src/evaluate_final.py` préparé : par défaut, lecture de la configuration seulement ; l'évaluation sur le test ne s'exécute qu'avec `--execute-after-comparison`, après le choix commun. Aucun score de test calculé.
- A : rapport de la partie A commencé, hors du dépôt.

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

### 2026-12-13 — Livraison A, revue et fusion de la PR #1

- A : conclusion de l'EDA affinée (`27b6515`) ; suivi Optuna complété et script final préparé (`b2899b7`) ; résultats Random Forest documentés dans le README (`8a53e2f`) ; captures MLflow conservées localement, hors du suivi Git, dans `reports/random_forest/screenshots/` (`4fb71bb`).
- A : port 5000 occupé par un service macOS (Control Center) : serveur MLflow relancé sur `127.0.0.1:5001` avec la même base ; option `--tracking-uri` ajoutée au script RF (port 5000 par défaut, selon les conventions). Ajout dans le parent de `trial_budgets.csv` et `best_f1_by_budget.png` (meilleur F1 selon le nombre d'essais).
- A : **PR #1** ouverte (`feat/optuna-random-forest` → `main`).
- B : **revue de la PR #1** : 4 commentaires sur des lignes précises (formulation du port 5001 propre à une machine dans le README, tag `student` absent du run final, numérotation « essai 13 » / `trial_12`, variables globales non déclarées), non bloquants ; commentaire général ; **approbation**. PR #1 **fusionnée** dans `main` (`d69bac1`).
- B : `main` fusionné dans `feat/optuna-logistic-regression` : **conflit sur `JOURNAL.md`** (modifié des deux côtés), résolu à la main en conservant les apports des deux membres.
- @MyriDi ajoutée comme collaboratrice du dépôt (droits d'écriture).

### 2026-12-13 — PR #2 à #5, arrivée de C, choix du modèle

- A : **PR #3** (`fix` suite à la revue de la PR #1) : ports 5000/5001 décrits de façon générale dans le README, tag `student` (A/B) dans le run final, `trial_budgets.csv` et `best_f1_by_budget.png` déclarés optionnels dans `CONVENTIONS.md`, affichage `trial_12` et message d'erreur explicite dans le script RF. Fusionnée.
- B : **PR #2** (`feat/optuna-logistic-regression` → `main`) : EDA, script LR, ajouts à `CONVENTIONS.md` (section 6 bis : contenu du run parent ; `zero_division=0`). Relue par A : 2 remarques (variables globales `X_train`… à `None` si la fonction est importée ; phrase « 16 variables » dans la conclusion de l'EDA). Fusionnée.
- B : **PR #4** (`fix/revue-pr2`, `fad4dbb`) : `RuntimeError` explicite dans `objective_lr` si les données ne sont pas chargées (testé par import) ; conclusion de l'EDA corrigée en « 15 variables catégorielles textuelles » (`SeniorCitizen` déjà en 0/1). Réponses postées sur la PR #2. Fusionnée par A.
- C (@MyriDi) rejoint le projet avec un troisième modèle, **XGBoost**. **PR #5** (`feat/optuna-xgboost`) fusionnée par elle-même **sans revue**. Meilleur essai annoncé : `trial_10`, F1 de validation 0,6108.
- Problèmes relevés dans la PR #5 :
  - prétraitement propre (`src/preprocessing.py`, chemin absolu vers sa machine) et découpage 60/40 puis 50/50, différent de `data_prep.py` → les scores ne sont pas strictement comparables aux nôtres ;
  - run parent `study_XGBoost_V2` et stockage Optuna SQLite au lieu des noms des conventions ;
  - doublons des scripts RF et LR dans `scripts/`, `.vscode/settings.json`, notebooks et rapports d'exploration en plus ;
  - `xgboost` absent de `requirements.txt`.
- Choix : **ne pas annuler la fusion** (*revert*) ni réécrire l'historique de `main`, déjà partagé ; correction par une nouvelle PR de C (`fix/xgboost-conventions`), relue par B. Consignes de correction transmises à C.
- Études RF et LR exécutées sur le serveur de B : 62 runs (`study_LogisticRegression` F1 0,6314 ; `study_RandomForest` F1 0,6300, légèrement différent de celui de A : la RF n'est pas reproduite à l'identique entre macOS et Windows malgré `random_state=42`).
- **Modèle retenu : Random Forest** (`trial_12` de A, F1 de validation 0,6329), devant la Logistic Regression (0,6314) et XGBoost (0,6108). Comparaison et conclusion rédigées dans le rapport (sections 12 et 13).
- L'évaluation finale (section 6 du TP) est confiée à A, sur sa machine, à partir de son run `trial_12`.

### 2026-12-13 — Fin du projet : PR #6 et #7, évaluation finale

- B : **PR #6** (`docs/journal-readme`) : ce journal et le README (équipe de trois, section Logistic Regression, comparaison des trois modèles, procédure de reproduction). Fusionnée par A.
- C : **PR #7** (`fix/xgboost-conventions`) : script déplacé dans `src/optuna_xgboost.py` et branché sur `get_datasets()` de `data_prep.py`, noms et tags conformes (`study_XGBoost`, `student=C`), `xgboost==3.4.1` dans `requirements.txt`, XGBoost ajouté dans `CONVENTIONS.md`, suppression des doublons (`scripts/`, `src/preprocessing.py`, `.vscode/`, base SQLite Optuna, notebooks vides). Fusionnée par C elle-même, **sans revue**, alors que la description demandait une relecture. L'étude n'a pas été relancée avec le script corrigé : les chiffres XGBoost (0,6108) restent ceux de l'ancien découpage, donc indicatifs.
- C : un commit poussé directement sur `main` (`1263ab0`, ligne XGBoost dans le README), hors PR.
- A : **évaluation finale** avec `evaluate_final.py --execute-after-comparison` à partir de `trial_12` : réentraînement sur train + validation (5 634 clients), évaluation sur le test (1 409 clients). **Test : accuracy 0,7580, precision 0,5312, recall 0,7513, F1 0,6224, ROC-AUC 0,8401.** Run `final_RandomForest`, modèle enregistré dans le Model Registry sous `telco_churn_best_model`.
- Écart validation → test : F1 0,6329 → 0,6224 (≈ −0,01), attendu car le meilleur essai est choisi sur la validation (score un peu optimiste) ; écart faible → bonne généralisation. Recall identique (0,7513), ROC-AUC un peu plus élevé (0,834 → 0,840).
- B : finalisation (branche `docs/finalisation`) : tableau de `CONVENTIONS.md` réparé (séparateur à 4 colonnes après l'ajout de C), section XGBoost et résultats de test dans le README, ce journal.
- Rapport : sections 12 à 14 complétées (comparaison, conclusion, modèle final et Registry) ; phrase de la section 12 corrigée (XGBoost n'a pas été optimisé dans les mêmes conditions).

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
- **Versions fixées** dans `requirements.txt` (mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5…) : favorise la reproductibilité ; les graines, le CSV, le prétraitement et la configuration doivent aussi être identiques.

### Préparation des données (`src/data_prep.py`)

- **Prétraitement unique et partagé** : l'énoncé impose le même découpage et les mêmes règles pour les deux membres ; un seul module évite toute divergence.
- **`customerID` supprimé** : identifiant sans valeur prédictive.
- **`TotalCharges` → numérique, valeurs vides remplacées par 0** : les lignes concernées ont toutes `tenure = 0` (clients pas encore facturés), 0 est donc la valeur logique plutôt qu'une suppression ou une moyenne. C'est une **règle métier**, pas une valeur apprise sur les données : elle s'applique aux trois ensembles sans fuite d'information.
- **Cible `Churn`** : Yes → 1, No → 0.
- **Variables catégorielles en one-hot avec `drop_first=True`** : évite la colinéarité parfaite entre colonnes, utile pour la Logistic Regression, sans gêner la Random Forest.
- **Normalisation (`StandardScaler`) de `tenure`, `MonthlyCharges`, `TotalCharges`** uniquement ; `SeniorCitizen` est déjà binaire. Le scaler est ajusté **sur le train seulement** pour éviter toute fuite d'information depuis la validation ou le test.
- **Découpage stratifié 60 / 20 / 20 (train / validation / test), `random_state=42`** :
  - trois ensembles car Optuna sélectionne sur la validation (score optimiste) et l'énoncé exige un test jamais vu pendant l'optimisation ;
  - 20 % = 1 409 clients, dont environ 374 qui partent : assez de positifs pour un F1 / recall raisonnablement stable, même si les scores restent soumis à la variabilité du découpage ;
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
  - Constat du 13/12 : vrai pour la LR (même F1 0,6314 partout), pas tout à fait pour la RF (0,6329 sur macOS, 0,6300 sur Windows). Les chiffres de A sont gardés comme référence.

### Choix du modèle final

- **Critère** : F1-score de validation (classe minoritaire, 26,5 % de churn), le test restant inutilisé jusqu'au choix.
- **Hyperparamètres choisis sur la validation, jamais sur le test** : sinon le test servirait à choisir, deviendrait une deuxième validation, et son score serait trop optimiste (fuite d'information). Le test n'est utilisé qu'une fois, après le choix, pour une estimation sans biais.
- **Random Forest retenue** (F1 0,6329, recall 0,751, ROC-AUC 0,834). L'écart avec la LR (0,6314) est faible ; XGBoost a la meilleure accuracy (0,816) et le meilleur ROC-AUC (0,859) mais un recall plus faible (0,546), donc un F1 plus bas, et son découpage différent rend la comparaison indicative.
- **Pas d'attente de la correction de C** pour l'évaluation finale : même corrigé, XGBoost resterait sous les deux autres modèles en F1.
- **Évaluation finale par A** : le run `trial_12` choisi est dans la base MLflow de A ; `evaluate_final.py` lit ses paramètres par son identifiant.

### Erreurs à ne pas refaire

- **Fusionner sa propre PR sans revue** : le point d'entrée de `main` doit toujours être relu par un autre membre.
- **Corriger après coup** : sur une branche déjà partagée, on préfère une PR de correction (*fix forward*) à un `revert` ou à une réécriture d'historique (`reset`, `push --force`).

---

## Prochaines étapes

- [x] A : créer et pousser `feat/optuna-random-forest` ; EDA `notebooks/eda.ipynb` ; `src/optuna_random_forest.py` exécuté avec 30 essais.
- [x] B : EDA `notebooks/eda_logistic_regression.ipynb` ; `src/optuna_logistic_regression.py` exécuté avec 30 essais sur le serveur MLflow.
- [x] PR #1 (A) : revue par B, approbation, fusion dans `main`.
- [x] PR #2 (B) : mise à jour avec `main` (conflit sur ce journal résolu), revue par A, corrections (PR #4), fusion.
- [x] PR #3 (A) : corrections suite à la revue de la PR #1, fusion.
- [x] Ajouter dans `CONVENTIONS.md` les éléments du run parent (section 6 bis).
- [x] Section 5 : études réunies sur le serveur de B, comparées ; Random Forest retenue.
- [x] Section 6 (A) : `evaluate_final.py --execute-after-comparison` (test + Registry `telco_churn_best_model`).
- [x] C : PR #7 `fix/xgboost-conventions` (fusionnée sans revue).
- [x] Section 7 : README avec procédure de reproduction et résultats de test.
- [x] Section 8 : rapport commun.
- [ ] Facultatif : relancer `python src/optuna_xgboost.py` avec le découpage commun pour rendre les chiffres XGBoost strictement comparables.
