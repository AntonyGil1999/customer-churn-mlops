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
| 1.3.b Créer sa branche | ✅ A et B ; branche A publiée |
| 1.3.c–e Modifications, 3 commits significatifs, push | A : 5 commits significatifs avec EDA, optimisation, préparation finale, résultats et documentation ; PR/revue/fusion restantes |
| 1.3.f–h Pull Request, revue de code, fusion | ⬜ |
| 2. Préparation des données — prétraitement commun | ✅ Fait (`src/data_prep.py`) |
| 2. Préparation des données — analyse exploratoire | ✅ Notebook A exécuté et conclusion rédigée |
| 3. Configuration MLflow dans le code | ✅ A ; B à confirmer |
| 4. Optimisation Optuna (30 trials, parent/child runs) | ✅ A : 30 essais terminés ; B à confirmer |
| 5. Analyse et comparaison dans MLflow | ⬜ |
| 6. Modèle final : réentraînement, test, Model Registry | Script préparé ; exécution Test Telco en attente de la comparaison |
| 7. README final (serveur MLflow + reproduction) | Documentation A complétée ; résultats finaux à ajouter après comparaison |
| 8. Rapport de synthèse | Partie Random Forest préparée hors du dépôt ; partie B et conclusion commune à compléter |

---

## Journal

### 2026-12-13

- Conclusion EDA reformulée par Yunqi, sans changement du code ni des sorties ; commit `27b6515`.
- Suivi Optuna et script final : commit `b2899b7`. Cette livraison documentaire constitue le cinquième commit A.
- Livraison A : budget Optuna réglable (30 essais par défaut), exports de validation et script final préparé.
- README actualisé : consultation des résultats, port alternatif 5001 et index des captures.
- Port 5000 occupé par Control Center macOS ; serveur MLflow relancé sur 127.0.0.1:5001 avec la base existante. Option `--tracking-uri` ajoutée au script RF ; port 5000 conservé par défaut selon les conventions.
- Captures réelles de l'interface MLflow enregistrées dans `reports/random_forest/screenshots/` (expérience/Trials, meilleur essai, matrice, ROC et évolution du F1).
- Vérification du 13 décembre : 30 enfants FINISHED, 30 modèles et 60 graphiques présents. Aucun entraînement Telco ni score Test relancé pour cette livraison.
- PR, revue croisée, fusion, comparaison et évaluation finale restent à faire. La branche B a reçu de nouveaux commits distants ; son intégration reste à réaliser.

### 2026-12-01

- Branche A `feat/optuna-random-forest` créée et publiée ; conventions de main intégrées.
- EDA exécutée, conclusion complétée et publiée : commit `6e68cff`.
- Script Random Forest ajouté avec le suivi MLflow : commit `cde3b4c`.
- Ajout local du budget réglable et des courbes de suivi ; 30 essais conservés pour le TP. Cette modification et la documentation restent à commiter.
- Exécution Random Forest de 30 essais terminés, regroupés sous le parent `study_RandomForest` (`8a82ef1a0d2348029f0c51592c7badb1`).
- Meilleur enfant : `trial_12` (`699cd6ce2e1740108f2d7b5f2dd03066`), F1 Validation = 0,632883.
- Autres métriques Validation : accuracy 0,768630 ; precision 0,546693 ; recall 0,751337 ; ROC-AUC 0,833776.
- Matrice de confusion Validation : 802 vrais négatifs, 233 faux positifs, 93 faux négatifs, 281 vrais positifs.
- Vérification des sauvegardes : 30 ensembles de paramètres et métriques, 30 modèles, 30 courbes ROC et 30 matrices de confusion.
- Exports copiés dans `reports/random_forest/`. Réanalyse du meilleur modèle sur Validation uniquement, sans nouvel entraînement Telco.
- README actualisé et rapport de la partie A créé dans le dossier `gestion ia`, hors de `TP_MLOps`.
- `src/evaluate_final.py` préparé : par défaut, lecture de configuration uniquement ; exécution finale activable après choix commun. Les vérifications du chemin d'évaluation utilisent uniquement des données simulées.
- Comparaison avec Logistic Regression, évaluation finale Telco et enregistrement dans le registre : en attente. Aucun score Test Telco calculé.

### 2026-11-30

- Création du dépôt GitHub public `AntonyGil1999/customer-churn-mlops`, branche par défaut `main`.
- @yunqiii ajoutée comme collaboratrice (droits d'écriture), invitation acceptée.
- Création de l'environnement conda `mlflow-env` (Python 3.12) et installation des dépendances.
- Serveur MLflow lancé et testé sur http://127.0.0.1:5000.
- Ajout du prétraitement commun `src/data_prep.py` sur `main`, testé sur le vrai dataset.
- Versions des dépendances fixées dans `requirements.txt`.
- Vérification croisée (Windows / macOS) : même découpage 4225 / 1409 / 1409, 30 features, 26,5 % de churn dans chaque ensemble.
- Branche `feat/optuna-logistic-regression` créée et poussée sur GitHub.
- Environnements comparés : versions identiques chez les deux membres (Python 3.12.16, mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5, matplotlib 3.11.2, seaborn 0.13.2, jupyter 1.1.1).

---

## Décisions

### Organisation Git

- **Dépôt public** : le correcteur peut consulter le lien du rapport sans invitation.
- **Branche `main` commune** : personne ne commite directement dessus pour le travail de modélisation ; tout passe par une Pull Request relue par le binôme. Seul le socle commun (README, requirements, prétraitement, ce journal) a été posé directement sur `main`, avant la création des branches.
- **Une branche par modèle**, nommée `feat/optuna-<modèle>` comme dans l'énoncé.
- **Mise à jour des branches** : quand `main` change, chacun fait `git checkout main && git pull`, puis `git checkout <sa-branche> && git merge main`.
- **Non versionnés** (`.gitignore`) : le dataset (`data/`), les runs MLflow (`mlruns/`, `mlartifacts/`, `mlflow.db`), les PDF du cours.

### Environnement

- **conda + Python 3.12**, comme demandé dans l'énoncé.
- **Versions fixées** dans `requirements.txt` (mlflow 3.18.0, optuna 5.1.0, scikit-learn 1.9.1, pandas 3.1.1, numpy 2.5.5…) : favorise la reproductibilité ; les graines, le CSV, le prétraitement et la configuration doivent aussi être identiques.

### Préparation des données (`src/data_prep.py`)

- **Prétraitement unique et partagé** : l'énoncé impose le même découpage et les mêmes règles pour les deux membres ; un seul module évite toute divergence.
- **`customerID` supprimé** : identifiant sans valeur prédictive.
- **`TotalCharges` → numérique, valeurs vides remplacées par 0** : les 11 lignes concernées ont `tenure = 0` (clients pas encore facturés), 0 est donc la valeur logique plutôt qu'une suppression ou une moyenne.
- **Cible `Churn`** : Yes → 1, No → 0.
- **Variables catégorielles en one-hot avec `drop_first=True`** : évite la colinéarité parfaite entre colonnes, utile pour la Logistic Regression, sans gêner la Random Forest.
- **Normalisation (`StandardScaler`) de `tenure`, `MonthlyCharges`, `TotalCharges`** uniquement ; `SeniorCitizen` est déjà binaire. Le scaler est ajusté **sur le train seulement** pour éviter toute fuite d'information depuis la validation ou le test.
- **Découpage stratifié 60 / 20 / 20 (train / validation / test), `random_state=42`** :
  - trois ensembles car Optuna sélectionne sur la validation (score optimiste) et l'énoncé exige un test jamais vu pendant l'optimisation ;
  - 20 % = 1409 clients dont environ 374 clients désabonnés ; les scores restent soumis à la variabilité du découpage ;
  - stratification : 26,5 % de churn conservé dans chaque ensemble.
- **Évaluation finale** (`get_final_datasets()`) : train + validation fusionnés pour le réentraînement, même ensemble de test.

---

## Prochaines étapes

- [x] A : créer et pousser `feat/optuna-random-forest`.
- [x] Analyse exploratoire A : `notebooks/eda.ipynb` exécuté et publié.
- [x] A : `src/optuna_random_forest.py` exécuté avec 30 essais.
- [x] Enregistrer la livraison A du 13 décembre dans des commits distincts sur sa branche.
- [ ] Ouvrir la PR A, effectuer la revue croisée puis fusionner les contributions.
- [ ] B : terminer et publier `src/optuna_logistic_regression.py` et ses résultats.
- [ ] Comparer les deux études sur un même serveur MLflow.
- [ ] Choisir le modèle puis exécuter l'évaluation finale et compléter le rapport commun.
