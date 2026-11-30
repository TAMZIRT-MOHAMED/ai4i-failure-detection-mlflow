# Tâche 3 — Configurer le suivi MLflow commun

Mohamed TAMZIRT pilote le suivi. Le module `src.tracking` configure l’expérience `ai4i-failure-detection`, journalise les paramètres du protocole, le commit et une empreinte des sources. `MLFLOW_TRACKING_URI` désigne le serveur commun. Les runs de contrôle sont marqués `stage=tracking-check`.

Sur le poste qui héberge le suivi, démarrer le serveur depuis la racine du dépôt.

```bash
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --host 127.0.0.1 --port 5001 --workers 1
```

Sur ce poste, vérifier les deux clients.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.tracking --author ss
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.tracking --author mt
```

Les deux commandes ont réussi sur le poste de travail. Chacune a déposé puis téléchargé `check.json` via le serveur. Le run Salma est `75948e561b8e48c88f8dcc2438d89138` et le run Mohamed est `1b2e83bd749b416b950bb3c152258217`. [Module de suivi](../../src/tracking.py)

Pour accéder au serveur depuis le second ordinateur du réseau local, remplacer `IP_HOTE` dans cette commande par l’adresse IPv4 du poste hôte. Arrêter le serveur précédent avant de relancer.

```bash
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --host 0.0.0.0 --port 5001 --workers 1 --allowed-hosts 'localhost:*,127.0.0.1:*,IP_HOTE:*'
```

Sur le second poste, exécuter le contrôle avec `MLFLOW_TRACKING_URI=http://IP_HOTE:5001` puis vérifier que les runs apparaissent dans la même expérience. Le serveur relaie les artefacts, ce qui permet de les récupérer depuis chaque client. L’accès depuis le second ordinateur reste à vérifier. [Documentation du serveur MLflow](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
