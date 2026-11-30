# Tâche 9 — Recharger le pipeline dans une nouvelle session

Mohamed TAMZIRT pilote le rechargement. Le script récupère le pipeline par l’URI conservée dans `reports/final_evaluation.json`, puis utilise `predict_proba` et le seuil enregistré pour produire les prédictions. [Script de prédiction](../../src/predict.py)

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.predict
```

Par défaut, le script télécharge les cinq observations de démonstration depuis le run final. Elles proviennent du développement, avec trois exemples de classe 0 et deux de classe 1. Il compare les probabilités avec une tolérance absolue de `1e-12` et vérifie l’égalité des classes avec les résultats calculés avant sauvegarde.

Le contrôle a été effectué dans une nouvelle session Python et depuis un autre répertoire contenant les scripts et le rapport final. Le pipeline et les exemples ont été téléchargés depuis le serveur MLflow.

Pour prédire sur un CSV contenant les six colonnes d’entrée, fournir son chemin et celui du CSV de sortie.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.predict --input chemin/observations.csv --output predictions.csv
```

Sur le second ordinateur physique, utiliser l’adresse `http://IP_HOTE:5001` du serveur commun après le contrôle réseau de la tâche 3, puis exécuter la commande par défaut. Le contrôle matériel entre les deux ordinateurs reste à effectuer. [Configuration réseau](task_3_mohamed.md)
