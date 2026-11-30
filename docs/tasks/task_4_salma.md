# Tâche 4 — Construire le pipeline de régression logistique

Salma SAID pilote ce pipeline. `build_model("logreg", "standard")` construit un `Pipeline` qui encode `Type` par `OneHotEncoder(handle_unknown="ignore")`, standardise les cinq mesures par `StandardScaler`, puis applique `LogisticRegression(C=1.0, max_iter=2000, random_state=42)`. La variante `balanced` ajoute `class_weight="balanced"`. [Construction des modèles](../../src/models.py)

La vérification sur le premier pli a contrôlé que les moyennes du scaler correspondent exactement aux 6 400 observations d’entraînement de ce pli. Le pipeline produit deux probabilités pour chacune des 1 600 observations de validation. Le prétraitement est cloné et ajusté avec le classifieur dans chaque pli.

La tâche 6 exécute et enregistre les deux configurations sur les cinq plis communs.
