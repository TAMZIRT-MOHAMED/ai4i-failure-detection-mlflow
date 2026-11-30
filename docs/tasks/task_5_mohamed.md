# Tâche 5 — Évaluer et interpréter les forêts aléatoires

Les deux configurations de Mohamed TAMZIRT utilisent 200 arbres, `min_samples_leaf=1`, la graine 42 et les mêmes cinq plis. La variante `standard` utilise `class_weight=None` et la variante `balanced` utilise `class_weight="balanced"`. `Type` est encodé par indicatrices et les mesures conservent leur échelle.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.train --family rf --author mt
```

| Variante | Average Precision moyenne | Écart-type | Précision moyenne | Rappel moyen | Fausses alertes | Pannes manquées |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 0,777846 | 0,024453 | 0,880592 | 0,498182 | 19 | 136 |
| balanced | 0,747291 | 0,030350 | 0,907093 | 0,387542 | 11 | 166 |

La forêt standard obtient la meilleure Average Precision. Au seuil de 0,5, la pondération réduit les fausses alertes de 19 à 11 et augmente les pannes manquées de 136 à 166. Les comptes portent sur les 8 000 prédictions de validation, chaque observation étant évaluée une fois. Les moyennes de précision et de rappel sont calculées par pli.

Les runs sont `e4c73e29caef4cef911629623a5d5bf4` pour `rf-standard-mt` et `f1a90503654f4bbd8655c048e48bbdba` pour `rf-balanced-mt`. Leurs artefacts contiennent les sources et les cinq scores détaillés. [Tableau complet](../../reports/validation.csv)
