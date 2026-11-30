# Issue 1 — Fixer le protocole commun de validation

Ce protocole s’applique à la référence `baseline-prior`, à la régression logistique de Salma SAID et à la forêt aléatoire de Mohamed TAMZIRT. Le code partagé fournit le découpage, les plis et les métriques. [Plan de travail](../plan.md) · [Module de validation](../../src/validation.py)

## Données et variables

Le CSV AI4I versionné contient 10 000 observations. La cible est `Machine failure` et sa classe `1` indique une défaillance. Les pipelines reçoivent exactement ces six colonnes, dans cet ordre. [Fiche des données](../../data/README.md)

| Colonne | Rôle |
| --- | --- |
| `Type` | Type de produit, variable catégorielle |
| `Air temperature [K]` | Température de l’air |
| `Process temperature [K]` | Température du procédé |
| `Rotational speed [rpm]` | Vitesse de rotation |
| `Torque [Nm]` | Couple |
| `Tool wear [min]` | Usure de l’outil |

La liste `FEATURES` exclut les identifiants `UDI` et `Product ID` ainsi que les indicateurs de défaillance `TWF`, `HDF`, `PWF`, `OSF` et `RNF`.

## Découpage et validation croisée

1. Charger le CSV dans son ordre d’origine avec `load_dataset()`.
2. Utiliser `split_dataset()` pour obtenir 8 000 observations de développement et 2 000 observations de test final. Le découpage est stratifié sur la cible avec `test_size=0.2` et `random_state=42`.
3. Construire les cinq plis sur le développement avec `validation_folds(X_dev, y_dev)`. Le module utilise `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Chaque pli entraîne le modèle sur 6 400 observations et l’évalue sur 1 600 observations. Chaque observation de développement sert à la validation une fois.
4. Appeler `evaluate_validation(pipeline, X_dev, y_dev, folds)` puis `summarize_validation(scores)` pour obtenir les agrégats de chaque configuration. Le prétraitement et le classifieur sont ajustés à l’intérieur de chaque pli d’entraînement. L’Average Precision moyenne sur les cinq plis détermine le choix du modèle.
5. Après la sélection, réentraîner le pipeline retenu sur l’ensemble du développement, puis l’évaluer sur les 2 000 observations réservées.

## Métriques communes

Le calcul utilise la colonne de probabilité correspondant à la classe `1` dans `classes_`. Les scores au seuil utilisent la règle `probabilité >= 0.5` pour prédire une défaillance.

| Mesure | Calcul et interprétation |
| --- | --- |
| Average Precision | Calculée à partir des probabilités, avant seuillage. Rapporter la moyenne des cinq plis et leur écart-type (`ddof=0`). |
| Précision | Part des alertes qui correspondent à une défaillance. La convention donne 0 si le modèle ne déclenche aucune alerte. |
| Rappel | Part des défaillances détectées. La convention donne 0 si aucune défaillance n’est présente dans le jeu évalué. |
| Faux positifs et faux négatifs | Comptes des fausses alertes et des pannes manquées. Rapporter chaque pli et la somme sur les cinq plis. |

## Conventions MLflow

L’expérience s’appelle `ai4i-failure-detection`. Les candidats suivent le format `famille-variante-initiales`, en minuscules, par exemple `logreg-standard-ss` et `rf-standard-mt`. La référence garde son nom `baseline-prior`. Le paramètre `MLFLOW_TRACKING_URI` désigne le serveur de suivi.

- Pour chaque run candidat, consigner les hyperparamètres, le commit, `dataset_sha256`, `cv_folds_sha256`, `random_state` et `decision_threshold`.
- À l’étape MLflow correspondant au numéro du pli, de 1 à 5, enregistrer `cv_average_precision`, `cv_precision`, `cv_recall`, `cv_false_positives` et `cv_false_negatives`.
- Pour comparer les configurations, utiliser `cv_average_precision_mean`, `cv_average_precision_std`, `cv_precision_mean`, `cv_recall_mean`, `cv_false_positives_total` et `cv_false_negatives_total`. Échanger l’identifiant du run et les résultats des cinq plis dans leur ordre d’origine.

La commande `.venv/bin/python -m src.train` enregistre les métriques et les empreintes de la référence avec ces mêmes clés. [Implémentation de la référence](../../src/train.py)

## Vérification sur les deux ordinateurs

Depuis la racine du dépôt, installer les dépendances épinglées selon le README, puis exécuter cette commande sur chaque poste. [Installation](../../README.md#reproduire-lexpérience-sous-ubuntu)

```bash
.venv/bin/python -m src.validation
```

Les deux sorties doivent correspondre aux valeurs suivantes. L’empreinte des plis couvre les listes ordonnées des indices d’entraînement et de validation rapportés aux lignes du CSV, numérotées à partir de zéro après l’en-tête.

```text
dataset_sha256=dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e
cv_folds_sha256=4531b4eeb7fdbe1ffb74de275f0a9830a580033549109a50ea21309a6d4c2c29
Développement : 8000 observations | Test final : 2000 observations
Pli 1 : 6400 entraînement, 1600 validation, 54 défaillances en validation
Pli 2 : 6400 entraînement, 1600 validation, 54 défaillances en validation
Pli 3 : 6400 entraînement, 1600 validation, 54 défaillances en validation
Pli 4 : 6400 entraînement, 1600 validation, 54 défaillances en validation
Pli 5 : 6400 entraînement, 1600 validation, 55 défaillances en validation
```

Sur le poste de travail, deux copies de travail ont produit les mêmes empreintes et les mêmes indices que la référence initiale. Un run MLflow isolé a reproduit l’Average Precision moyenne de **0,033875** et enregistré les métriques aux étapes 1 à 5. La vérification sur le second poste consiste à comparer ses deux empreintes aux valeurs ci-dessus.
