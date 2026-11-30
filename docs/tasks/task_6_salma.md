# Tâche 6 — Évaluer et interpréter les régressions logistiques

Les deux configurations de Salma SAID utilisent `C=1.0`, `max_iter=2000`, la graine 42 et les cinq plis communs. La variante `standard` utilise `class_weight=None` et la variante `balanced` utilise `class_weight="balanced"`. Le prétraitement est intégré dans le pipeline de la tâche 4.

```bash
env MLFLOW_TRACKING_URI=http://127.0.0.1:5001 .venv/bin/python -m src.train --family logreg --author ss
```

| Variante | Average Precision moyenne | Écart-type | Précision moyenne | Rappel moyen | Fausses alertes | Pannes manquées |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| standard | 0,468609 | 0,031854 | 0,760736 | 0,199327 | 20 | 217 |
| balanced | 0,440897 | 0,029897 | 0,137368 | 0,804444 | 1 367 | 53 |

La pondération améliore le rappel au seuil de 0,5 et augmente fortement les fausses alertes. La variante standard obtient une meilleure Average Precision. La forêt standard reste en tête sur le critère de sélection commun.

Les runs sont `97112e402e604e8fa20f2c7c76bd81e8` pour `logreg-standard-ss` et `0e2369e9edda45ec99cbde728cfd1fd8` pour `logreg-balanced-ss`. [Tableau complet](../../reports/validation.csv)
