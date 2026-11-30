# Détection de défaillances industrielles avec suivi des expériences MLflow

**Auteurs · Salma SAID et Mohamed TAMZIRT**

Le mini-projet vise à détecter une défaillance au moment de l’observation. La référence, la régression logistique et la forêt aléatoire sont comparées dans MLflow. Le pipeline retenu est sauvegardé et rechargé pour prédire dans une nouvelle session.

Le jeu de données synthétique UCI AI4I 2020 contient 10 000 observations, dont 339 défaillances. La cible binaire est `Machine failure`. Les six entrées sont le type de produit, les températures de l’air et du procédé, la vitesse de rotation, le couple et l’usure de l’outil. Les identifiants et les indicateurs `TWF`, `HDF`, `PWF`, `OSF` et `RNF` sont exclus des entrées. Le CSV, son empreinte et sa licence sont décrits dans la [documentation des données](data/README.md).

## Reproduire l’expérience sous Ubuntu

Utiliser **Python 3.12** (fourni par Ubuntu 24.04). Si Python ou le module `venv` manque sur Ubuntu 24.04, installer les paquets avec `sudo apt install python3.12 python3.12-venv`. Depuis la racine du dépôt cloné, créer l’environnement et installer les dépendances épinglées. Les commandes ci-dessous fonctionnent dans Bash et fish en appelant directement les exécutables de l’environnement.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Pour activer l’environnement dans le terminal, utiliser `source .venv/bin/activate.fish` sous fish ou `source .venv/bin/activate` sous Bash.

Dans ce terminal, démarrer le serveur MLflow local.

```bash
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --host 127.0.0.1 --port 5001 --workers 1
```

Dans un deuxième terminal, depuis la racine du dépôt, lancer la référence.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.train
```

Ouvrir l’expérience `ai4i-failure-detection`, puis le run `baseline-prior`. Sa fiche affiche `cv_average_precision_mean`, `failure_prevalence` et les paramètres, dont `dataset_sha256`. [Interface MLflow](http://127.0.0.1:5001)

La commande `.venv/bin/python -m src.train` utilise directement la base SQLite locale `mlflow.db` lorsque `MLFLOW_TRACKING_URI` est absente. Pour utiliser un serveur partagé, remplacer l’URL de `MLFLOW_TRACKING_URI` par celle du serveur.

Pour explorer les données de développement, ouvrir le notebook depuis la racine.

```bash
.venv/bin/python -m notebook exploration.ipynb
```

## Résultat obtenu

La séparation stratifiée avec `random_state=42` réserve 2 000 observations (20 %) au test final. Sur les 8 000 observations de développement, `DummyClassifier(strategy="prior")` est évalué avec cinq plis stratifiés, mélangés avec la même graine. Le calcul de l’Average Precision utilise les probabilités de la classe `1` (défaillance).

Le run `baseline-prior` a obtenu une Average Precision moyenne de **0,033875** sur les cinq plis. La proportion de défaillances est de **3,39 %** sur l’ensemble du CSV.

La forêt standard est sélectionnée avec une Average Precision moyenne de **0,777846** en validation. Son évaluation finale donne **0,782222** d’Average Precision, **0,90** de précision et **0,529412** de rappel au seuil de 0,5, avec 4 fausses alertes et 32 pannes manquées. [Comparaison](reports/validation.csv) · [Sélection](reports/selection.json) · [Résultat final](reports/final_evaluation.json)

## Parcours complet des tâches

Avec le serveur démarré, entraîner les deux configurations de chaque famille depuis la racine. Les runs partagent les mêmes plis. Le paramètre `--variant standard` ou `--variant balanced` permet de lancer une seule configuration.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.train --family rf --author mt
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.train --family logreg --author ss
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.compare
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.finalize
```

La finalisation réutilise les résultats déjà calculés lors d’une reprise. Pour présenter les résultats existants et vérifier le rechargement dans une nouvelle session, lancer la démonstration.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.demo
```

Pour prédire sur un nouveau CSV comportant les six entrées, utiliser `src.predict`.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.predict --input chemin/observations.csv --output predictions.csv
```

Les rapports de résultats sont conservés dans le dépôt. Les modèles et les artefacts sont stockés par MLflow localement. Le second ordinateur utilise l’URL du poste hôte pour y accéder. Les tests de rechargement ont été réalisés depuis deux processus et deux répertoires du même poste. Le contrôle entre les deux ordinateurs physiques et la répétition du binôme restent à effectuer. [Suivi commun](docs/tasks/task_3_mohamed.md) · [Plan et comptes rendus des tâches](docs/plan.md)

Pour une nouvelle installation MLflow indépendante, ajouter `--reports-dir /tmp/ai4i-resultats` aux commandes `src.compare`, `src.finalize` et `src.demo`. Ce dossier regroupera les rapports et les identifiants propres à cette installation.

Les tests de reprise de l’évaluation finale se lancent avec cette commande.

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Première publication sur GitHub

La création du dépôt utilise GitHub CLI, dont l’exécutable est `gh`. Sous Ubuntu, installer l’outil avec `sudo apt install gh` si nécessaire. Authentifier le compte dans le navigateur.

```bash
gh auth login --hostname github.com --git-protocol https --web
```

Lorsque le dépôt local est prêt et sans remote `origin`, créer le dépôt privé sur le compte authentifié et pousser les commits depuis la racine.

```bash
gh repo create ai4i-failure-detection-mlflow --private --source=. --remote=origin --push
```

Consulter l’URL et la visibilité avec `gh repo view --json url,visibility`. [Documentation GitHub CLI](https://cli.github.com/manual/gh_repo_create)
