# Tâche 7 — Sélectionner sur la validation

La comparaison retient **`rf-standard-mt`**, run `e4c73e29caef4cef911629623a5d5bf4`, avec une Average Precision moyenne de **0,777846** et un écart-type de **0,024453**. La référence vaut 0,033875. Le choix est appliqué automatiquement selon le critère fixé par le binôme. [Sélection enregistrée](../../reports/selection.json) · [Comparaison complète](../../reports/validation.csv)

Le script recherche les runs de validation terminés avec les mêmes empreintes du CSV et des plis, la même liste d’entrées et le même seuil. Il compare la référence, les deux forêts et les deux régressions logistiques. Le classement utilise d’abord l’Average Precision moyenne décroissante, puis l’écart-type croissant, le nom et l’identifiant du run pour rendre les égalités déterministes.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.compare
```

Le seuil reste fixé à **0,5**. Avec 19 fausses alertes et 136 pannes manquées sur les prédictions de validation, la forêt standard montre encore des défaillances manquées à ce seuil. La comparaison fournit ces comptes pour expliquer le compromis. Le jeu de test final intervient après ce choix.

Après l’évaluation finale, le run sélectionné est conservé en cas de répétition équivalente d’une configuration. Pour une installation MLflow indépendante, l’option `--reports-dir` permet de regrouper ses propres rapports dans un dossier distinct.

Un essai de référence a échoué lors de l’intégration à cause d’un conflit entre deux paramètres `random_state`. Les paramètres du classifieur utilisent désormais le préfixe `model__`. La reprise a réussi dans le run `ad0d90d0840f435b95176c96349de8e6`. Le classement utilise les runs terminés.
