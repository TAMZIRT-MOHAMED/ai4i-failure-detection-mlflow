# Tâche 8 — Réentraîner, évaluer et sauvegarder le pipeline final

Le pipeline `rf-standard-mt` a été réentraîné sur les 8 000 observations de développement. Sa sauvegarde MLflow inclut le prétraitement, les 200 arbres, un exemple d’entrée, une signature et les versions des dépendances. Le format de sérialisation choisi est `cloudpickle` pour ce pipeline construit par le projet. [Script de finalisation](../../src/finalize.py)

L’évaluation finale sur les 2 000 observations réservées a donné les résultats suivants au seuil de **0,5**.

| Mesure | Valeur |
| --- | ---: |
| Average Precision | 0,782221810 |
| Précision | 0,900000000 |
| Rappel | 0,529411765 |
| Fausses alertes | 4 |
| Pannes manquées | 32 |

La matrice a les classes réelles en lignes et les classes prédites en colonnes.

| Classe réelle | Prédiction 0 | Prédiction 1 |
| --- | ---: | ---: |
| 0 | 1 928 | 4 |
| 1 | 32 | 36 |

Le run final est `64e55cb39e714e85a0938122fbfe8564`. L’URI du pipeline est `models:/m-202515fafd444cf8a98634f0c50441ec`. Le rapport local et l’artefact `evaluation.json` contiennent les métriques et les empreintes du protocole. [Résultat final](../../reports/final_evaluation.json)

Sur le poste hôte, la commande de finalisation réutilise le rapport existant lors des exécutions suivantes. Le point de reprise local est écrit avant la journalisation réseau des scores. Un verrou local empêche deux finalisations simultanées dans le même dépôt.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.finalize
```

Le premier essai de sauvegarde a échoué avec la sérialisation automatique des arbres, avant le calcul des métriques sur le test. Le format explicite `cloudpickle` a permis la reprise. Le serveur conserve ce run échoué et le run final terminé pour la traçabilité. Une reprise après un échec de journalisation réutilise le point de reprise. Les reprises sont couvertes par les tests `tests/test_finalize.py`.

Le binôme lance la finalisation depuis le poste hôte commun et conserve son rapport. Les résultats du test final servent à présenter la performance du modèle retenu après sélection.
