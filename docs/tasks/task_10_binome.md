# Tâche 10 — Répéter la démonstration du binôme

La démonstration s’appuie sur les runs et les rapports déjà produits. Salma présente l’analyse et la régression logistique. Mohamed présente MLflow, les forêts et le rechargement. Le binôme expose le choix du modèle et l’évaluation finale.

1. Ouvrir `exploration.ipynb` et présenter les 271 défaillances sur le développement, les distributions et les choix de prétraitement.
2. Dans l’expérience `ai4i-failure-detection`, afficher les cinq runs de validation. Comparer l’Average Precision et expliquer les fausses alertes et les pannes manquées au seuil commun.
3. Présenter la sélection `rf-standard-mt`, son Average Precision moyenne de 0,777846 et l’évaluation finale de 0,782222. Montrer le run final et sa matrice de confusion.
4. Lancer la commande ci-dessous. Elle affiche la comparaison et le résultat final, puis ouvre une nouvelle session Python pour recharger le pipeline et vérifier les cinq prédictions de démonstration.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.demo
```

Les rapports sont accessibles dans le dépôt. Les pipelines et les artefacts restent sur le serveur MLflow, dans les emplacements locaux ignorés par Git. Pour une présentation depuis un autre poste, garder le serveur hôte accessible et utiliser son URL. Le suivi cloud est une extension facultative. [Comparaison](../../reports/validation.csv) · [Sélection](../../reports/selection.json) · [Résultat final](../../reports/final_evaluation.json)

Les essais de suivi ont été réalisés avec deux processus clients sur le même poste. La démonstration CLI et le rechargement en session séparée sont vérifiés localement. La répétition à deux personnes et le contrôle sur le second ordinateur physique restent à réaliser.
