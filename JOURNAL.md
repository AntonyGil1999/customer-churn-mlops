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
| 1.3.a Cloner le dépôt | ✅ Fait (les deux) |
| 1.3.b Créer sa branche | ✅ B · ⬜ A |
| 1.3.c–e Modifications, 3 commits significatifs, push | ⬜ |
| 1.3.f–h Pull Request, revue de code, fusion | ⬜ |
| 2. Préparation des données — prétraitement commun | ✅ Fait (`src/data_prep.py`) |
| 2. Préparation des données — analyse exploratoire | ✅ Fait par B (`notebooks/eda.ipynb`, analyse commune au binôme) |
| 3. Configuration MLflow dans le code | ⬜ (serveur `mlflow ui` testé) |
| 4. Optimisation Optuna (30 trials, parent/child runs) | ⬜ A · ⬜ B |
| 5. Analyse et comparaison dans MLflow | ⬜ |
| 6. Modèle final : réentraînement, test, Model Registry | ⬜ |
| 7. README final (serveur MLflow + reproduction) | ⬜ |
| 8. Rapport de synthèse | ⬜ |

---

## Journal

### 2026-11-30

- Création du dépôt GitHub public `AntonyGil1999/customer-churn-mlops`, branche par défaut `main`.
- @yunqiii ajoutée comme collaboratrice (droits d'écriture), invitation acceptée.
- Création de l'environnement conda `mlflow-env` (Python 3.12) et installation des dépendances.
- Serveur MLflow lancé et testé sur http://127.0.0.1:5000.
- Ajout du prétraitement commun `src/data_prep.py` sur `main`, testé sur le vrai dataset.
- Versions des dépendances fixées dans `requirements.txt`.
- Vérification croisée (Windows / macOS) : même découpage 4225 / 1409 / 1409, 30 features, 26,5 % de churn dans chaque ensemble.
- Branche `feat/optuna-logistic-regression` créée et poussée sur GitHub.
- B : notebook d'analyse exploratoire `notebooks/eda.ipynb` (aperçu, valeurs manquantes, cible, variables numériques et catégorielles, vérification du prétraitement) et aide-mémoire `COMMANDES.md`.
  Constats : 7043 clients, 21 colonnes, 0 doublon ; 11 `TotalCharges` vides (toutes `tenure = 0`) ; cible déséquilibrée 73,5 % No / 26,5 % Yes → F1-score plutôt que l'accuracy ; 16 variables catégorielles.
- Environnements comparés : versions identiques chez les deux membres (Python 3.12.16, mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2, jupyter 1.1.1).

---

## Décisions

### Organisation Git

- **Dépôt public** : le correcteur peut consulter le lien du rapport sans invitation.
- **Branche `main` commune** : personne ne commite directement dessus pour le travail de modélisation ; tout passe par une Pull Request relue par le binôme. Seul le socle commun (README, requirements, prétraitement, ce journal) a été posé directement sur `main`, avant la création des branches.
- **Une branche par modèle**, nommée `feat/optuna-<modèle>` comme dans l'énoncé.
- **Mise à jour des branches** : quand `main` change, chacun fait `git checkout main && git pull`, puis `git checkout <sa-branche> && git merge main`.
- **Non versionnés** (`.gitignore`) : le dataset (`data/`), les runs MLflow (`mlruns/`, `mlartifacts/`, `mlflow.db`), les PDF du cours.

- **Une seule analyse exploratoire, commune**, réalisée par B : le dataset et le prétraitement sont les mêmes pour les deux, et un notebook modifié en parallèle par deux personnes provoque des conflits Git difficiles à résoudre. A la relit et la commente lors de la revue de la Pull Request.
- **Constats clés de l'EDA** : contrat sans engagement (42,7 % de churn), faible ancienneté (médiane 10 mois chez les partants), fibre optique, chèque électronique et absence de support technique sont les facteurs les plus liés au churn ; `gender`, `PhoneService`, `MultipleLines` n'apportent presque rien.

### Environnement

- **conda + Python 3.12**, comme demandé dans l'énoncé.
- **Versions fixées** dans `requirements.txt` (mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5…) : garantit des résultats identiques chez les deux membres et la reproductibilité du meilleur modèle.

### Préparation des données (`src/data_prep.py`)

- **Prétraitement unique et partagé** : l'énoncé impose le même découpage et les mêmes règles pour les deux membres ; un seul module évite toute divergence.
- **`customerID` supprimé** : identifiant sans valeur prédictive.
- **`TotalCharges` → numérique, valeurs vides remplacées par 0** : les 11 lignes concernées ont `tenure = 0` (clients pas encore facturés), 0 est donc la valeur logique plutôt qu'une suppression ou une moyenne.
- **Cible `Churn`** : Yes → 1, No → 0.
- **Variables catégorielles en one-hot avec `drop_first=True`** : évite la colinéarité parfaite entre colonnes, utile pour la Logistic Regression, sans gêner la Random Forest.
- **Normalisation (`StandardScaler`) de `tenure`, `MonthlyCharges`, `TotalCharges`** uniquement ; `SeniorCitizen` est déjà binaire. Le scaler est ajusté **sur le train seulement** pour éviter toute fuite d'information depuis la validation ou le test.
- **Découpage stratifié 60 / 20 / 20 (train / validation / test), `random_state=42`** :
  - trois ensembles car Optuna sélectionne sur la validation (score optimiste) et l'énoncé exige un test jamais vu pendant l'optimisation ;
  - 20 % = 1409 clients dont ~373 churners : assez de positifs pour un F1 / recall stable ;
  - stratification : 26,5 % de churn conservé dans chaque ensemble.
- **Évaluation finale** (`get_final_datasets()`) : train + validation fusionnés pour le réentraînement, même ensemble de test.

---

## Prochaines étapes

- [ ] A : créer et pousser `feat/optuna-random-forest`.
- [ ] B : commiter et pousser l'analyse exploratoire (1er commit significatif).
- [ ] Scripts Optuna + MLflow : `src/optuna_random_forest.py` (A), `src/optuna_logistic_regression.py` (B).
