# Tâche 2 — Compléter l’analyse du développement

Salma SAID pilote cette tâche. Le notebook explore les 8 000 observations du développement après le découpage commun. Les cellules présentent la répartition de la cible, les valeurs manquantes, les types de produit et les distributions des cinq mesures par classe. [Notebook](../../exploration.ipynb)

Le développement contient 7 729 observations sans défaillance et 271 avec défaillance, soit 3,3875 % de la classe 1. Les six entrées présentent zéro valeur manquante. Les moyennes de couple sont de 39,65 Nm pour la classe 0 et de 50,17 Nm pour la classe 1. Les moyennes d’usure sont respectivement de 106,50 et 141,39 minutes. Ces associations dans les données synthétiques orientent l’exploration.

Les pipelines encoderont `Type` par indicatrices. La régression logistique standardisera les cinq mesures et la forêt utilisera leurs valeurs d’origine. Chaque transformation sera ajustée sur les seules observations d’entraînement du pli concerné. Le découpage commun conserve toutes les observations.

Depuis la racine, ouvrir le notebook et exécuter toutes les cellules.

```bash
.venv/bin/python -m notebook exploration.ipynb
```
