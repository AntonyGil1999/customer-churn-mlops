# Aide-mémoire des commandes — TP MLOps

Toutes les commandes utilisées dans le projet, dans l'ordre où on les a rencontrées, avec ce qu'elles font.
Fichier de révision : à compléter à chaque nouvelle étape.

> **Lire une commande** : `git checkout -b ma-branche`
> → `git` = le programme, `checkout` = la sous-commande (l'action), `-b` = une option, `ma-branche` = l'argument.

---

## 1. Environnement Python avec conda

Un **environnement** est une installation de Python isolée, avec ses propres paquets et versions.
On en crée un par projet pour ne pas mélanger les versions entre projets.

| Commande | Ce qu'elle fait |
|---|---|
| `conda env list` | Liste les environnements existants (l'actif est marqué `*`). |
| `conda create -n mlflow-env python=3.12` | Crée un environnement nommé (`-n`) `mlflow-env` avec Python 3.12. |
| `conda activate mlflow-env` | Active l'environnement : `python` et `pip` utilisent désormais celui-ci. Le nom apparaît entre parenthèses dans le terminal. |
| `conda deactivate` | Revient à l'environnement précédent. |
| `conda run -n mlflow-env <commande>` | Lance une commande dans l'environnement **sans l'activer** (utile dans un script). Ajouter `--no-capture-output` pour voir les messages en direct (ex. serveur MLflow). |
| `conda init powershell` | Configure conda pour PowerShell (une seule fois, puis fermer et rouvrir le terminal). Nécessaire si `conda activate` affiche `CondaError: Run 'conda init' before 'conda activate'`. |
| `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` | (PowerShell) Autorise l'exécution des scripts pour son compte, si PowerShell bloque le script de conda au démarrage. |

**Erreur « `mlflow` n'est pas reconnu »** : l'environnement n'est pas activé, donc le terminal ne trouve pas MLflow
(installé uniquement dans `mlflow-env`). Activer l'environnement, ou passer par `conda run -n mlflow-env …`.

## 2. Installer les paquets avec pip

| Commande | Ce qu'elle fait |
|---|---|
| `pip install mlflow` | Installe un paquet (la dernière version). |
| `pip install -r requirements.txt` | Installe tous les paquets listés dans le fichier (`-r` = « read from file »). |
| `pip install --dry-run -r requirements.txt` | Simule l'installation sans rien modifier : vérifie que les versions sont compatibles. |
| `pip list` | Liste les paquets installés et leur version. |

**`requirements.txt`** : la liste des paquets du projet. Avec `paquet==1.2.3`, la version est **fixée** :
tout le monde installe exactement la même, donc les résultats sont reproductibles.

Afficher les versions installées (pour comparer avec sa binôme) :

```bash
python -c "import sys, importlib.metadata as m; print('python', sys.version.split()[0]); [print(p, m.version(p)) for p in ['mlflow','optuna','scikit-learn','pandas','numpy','matplotlib','seaborn','jupyter']]"
```

`python -c "..."` exécute directement le code Python écrit entre guillemets, sans créer de fichier.

## 3. MLflow

| Commande | Ce qu'elle fait |
|---|---|
| `mlflow ui --port 5000` | Lance le serveur et l'interface web de MLflow sur http://127.0.0.1:5000. Le terminal reste occupé tant que le serveur tourne ; `Ctrl+C` pour l'arrêter. |

Les runs sont stockés localement (`mlflow.db`, `mlruns/`, `mlartifacts/`) : ces fichiers sont ignorés par Git.

## 4. Git — les bases (en local)

Git enregistre l'historique du projet sous forme de **commits** (des « photos » du projet à un instant donné).

| Commande | Ce qu'elle fait |
|---|---|
| `git init` | Transforme le dossier courant en dépôt Git (crée le dossier caché `.git`). |
| `git status` | Montre l'état : branche actuelle, fichiers modifiés, fichiers non suivis. **La commande à lancer en cas de doute.** |
| `git status -sb` | Version courte, avec l'avance/retard par rapport à GitHub (`[ahead 1]` = 1 commit pas encore poussé). |
| `git add <fichier>` | Prépare un fichier pour le prochain commit (zone de « staging »). |
| `git add .` | Prépare tous les fichiers modifiés du dossier. |
| `git commit -m "message"` | Crée un commit avec les fichiers préparés. Le message dit **ce qui a changé et pourquoi**. |
| `git log --oneline` | Affiche l'historique des commits, un par ligne. |
| `git diff` | Montre les modifications pas encore préparées. |
| `git mv <ancien> <nouveau>` | Renomme (ou déplace) un fichier **et** prépare ce changement pour le commit ; Git garde l'historique du fichier. Préférer à un renommage dans l'explorateur. |

**`.gitignore`** : liste des fichiers que Git doit ignorer (données, runs MLflow, PDF…). Ils n'apparaissent plus dans `git status`.

## 5. Git — les branches

Une **branche** est une ligne de travail parallèle. `main` est la branche commune ;
chacun travaille sur sa branche sans gêner l'autre, puis on fusionne.

| Commande | Ce qu'elle fait |
|---|---|
| `git branch` | Liste les branches locales ; la branche active est marquée `*`. |
| `git branch -r` | Liste les branches qui existent sur GitHub (`r` = remote). |
| `git branch -vv` | Liste les branches avec leur dernier commit et la branche GitHub suivie. |
| `git branch -m master main` | Renomme (`-m` = move) la branche `master` en `main`. |
| `git checkout -b feat/optuna-logistic-regression` | Crée (`-b`) une nouvelle branche et se place dessus. |
| `git checkout main` | Change de branche (se place sur `main`). |
| `git merge main` | Intègre dans la branche **actuelle** les commits de `main`. |

**Fast-forward** : quand on fait `git merge main` et que notre branche n'a aucun commit à elle,
Git avance simplement la branche au niveau de `main` (aucun conflit possible).

**Commit de fusion** : si notre branche a déjà ses propres commits, `git merge main` crée un commit
supplémentaire (« Merge … ») qui réunit les deux historiques.

**Conflit** : quand deux branches modifient le même endroit d'un même fichier (ou créent chacune
un fichier au **même chemin**), Git ne sait pas choisir et demande de trancher à la main.
Pour l'éviter : ne pas travailler à deux sur le même fichier, et donner des noms distincts
aux fichiers personnels (ex. `eda.ipynb` / `eda_logistic_regression.ipynb`).

## 6. Git — travailler avec GitHub (dépôt distant)

Le **dépôt distant** (remote) est la copie du projet sur GitHub. Il s'appelle `origin` par convention.

| Commande | Ce qu'elle fait |
|---|---|
| `git clone <url>` | Télécharge un dépôt GitHub sur son PC (dossier + historique + lien vers `origin`). |
| `git remote -v` | Affiche l'adresse du dépôt distant. |
| `git push` | Envoie les commits locaux de la branche actuelle vers GitHub. |
| `git push -u origin <branche>` | Premier envoi d'une nouvelle branche : la crée sur GitHub et la lie (`-u`) pour que les prochains `git push` / `git pull` suffisent. |
| `git push origin main` | Envoie la branche `main` (fonctionne même si on est sur une autre branche). |
| `git pull` | Récupère les nouveaux commits de GitHub **et** les intègre à la branche actuelle. |
| `git fetch` | Récupère les informations de GitHub **sans** modifier ses fichiers (pour voir ce qui a changé). |

**Routine quand `main` a changé sur GitHub** :

```bash
git checkout main          # aller sur main
git pull                   # récupérer la dernière version
git checkout feat/optuna-logistic-regression   # revenir sur sa branche
git merge main             # intégrer les nouveautés de main
```

## 7. GitHub CLI (`gh`)

`gh` permet de piloter GitHub depuis le terminal (au lieu du site web).

| Commande | Ce qu'elle fait |
|---|---|
| `gh auth login` | Connecte `gh` (et Git) à son compte GitHub, via le navigateur et un code à usage unique. |
| `gh auth status` | Vérifie qu'on est connecté et avec quel compte. |
| `gh repo create customer-churn-mlops --public --source=. --remote=origin --push` | Crée le dépôt sur GitHub (public), le relie au dossier courant (`--source=.`) sous le nom `origin`, et pousse les commits. |
| `gh api -X PUT repos/<propriétaire>/<dépôt>/collaborators/<pseudo> -f permission=push` | Invite un collaborateur avec les droits d'écriture (équivalent de *Settings → Collaborators* sur le site). |

À venir (étapes 1.3.f–h) : `gh pr create` (créer une Pull Request), `gh pr review` (revue de code), `gh pr merge` (fusionner).

## 8. Lancer le code du projet

| Commande | Ce qu'elle fait |
|---|---|
| `python src/data_prep.py` | Exécute le prétraitement commun et affiche la taille des ensembles train / validation / test (vérification). |
| `jupyter notebook` | Ouvre Jupyter dans le navigateur pour travailler sur les notebooks (nécessite l'environnement `mlflow-env` activé, sinon erreur « `jupyter-notebook` not found »). |
| `jupyter nbconvert --to notebook --execute --inplace notebooks/eda_logistic_regression.ipynb` | Exécute toutes les cellules d'un notebook sans l'ouvrir et enregistre les résultats dans le fichier. |

**Notebook dans VS Code** (alternative à `jupyter notebook`, pas besoin de terminal) :
1. Ouvrir le fichier `.ipynb` dans VS Code (extensions *Python* et *Jupyter* installées).
2. En haut à droite : **Select Kernel → Python Environments → mlflow-env** : le notebook utilise alors le Python et les paquets de cet environnement.
3. **Restart** puis **Run All** : relance le noyau Python et exécute toutes les cellules dans l'ordre.
4. Cellule de texte (Markdown) : double-clic pour modifier, `Échap` pour l'afficher. `Ctrl+S` pour enregistrer.

Le **kernel** est le programme Python qui exécute les cellules : s'il n'est pas sur `mlflow-env`, les imports (`seaborn`, `data_prep`…) échouent.
