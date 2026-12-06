# Guide de tournage — mini-projet AI4I et MLflow

Ce guide sert à enregistrer une démonstration fidèle du mini-projet réalisé par **Salma SAID et Mohamed TAMZIRT** (module Cloud_DevOps_MLOps_DataOps, ENSA Al Hoceïma). Prévoir environ **10 à 14 minutes**. Toutes les commandes ci-dessous sont pour **PowerShell**, depuis la racine du dépôt. Salma peut présenter les données, l'exploration et la régression logistique ; Mohamed peut présenter MLflow, les forêts aléatoires et la reprise ; la comparaison et la conclusion se présentent ensemble.

## 1. Préparer l'enregistrement

1. Ouvrir le projet dans VS Code et deux terminaux PowerShell à la racine du dépôt.
2. Vérifier que `.venv-win\Scripts\python.exe` existe. Si l'environnement n'est pas installé :

   ```powershell
   py -3.12 -m venv .venv-win
   .\.venv-win\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Préparer dans l'éditeur `README.md`, `src/validation.py`, `src/models.py`, `src/train.py`, `src/compare.py`, `src/finalize.py`, les fichiers de `reports/` et le rapport PDF.
4. Agrandir la police des terminaux et du navigateur pour que les chiffres restent lisibles dans la vidéo. Montrer une commande puis son résultat avant de passer à la séquence suivante.

**Important :** écrire l'URL exactement comme ci-dessous : `http://127.0.0.1:5001`. En PowerShell, ne pas ajouter de `\` devant `:` ni à la fin des lignes.

## 2. Présenter le sujet et les données (1 min)

**À dire :** « Nous cherchons à prédire une défaillance industrielle à partir du jeu de données synthétique UCI AI4I 2020. Il contient 10 000 observations et 339 défaillances. Le suivi des expériences est assuré par MLflow. »

Montrer `data/README.md`, puis la figure de répartition dans `asset/graphiques/repartition_classes.pdf` ou la section « Données » du rapport. Ouvrir aussi `exploration.ipynb` et montrer brièvement les distributions et la vérification des valeurs manquantes, sans relancer toutes les cellules pendant la prise. Expliquer que la classe positive représente une défaillance et qu'elle est rare (3,39 %).

## 3. Montrer le protocole reproductible (1 min)

Dans le **terminal 2** :

```powershell
.\.venv-win\Scripts\python.exe -m src.validation
```

Montrer les deux empreintes SHA-256 et les effectifs : 8 000 observations de développement, 2 000 de test, cinq plis stratifiés et graine 42. Dans `src/validation.py`, montrer les six variables retenues et la séparation du test avant l'entraînement. Les indicateurs de panne `TWF`, `HDF`, `PWF`, `OSF` et `RNF` ne servent pas de variables d'entrée.

## 4. Démarrer et montrer MLflow (2 min)

Dans le **terminal 1**, laisser cette commande tourner pendant toute la démonstration :

```powershell
.\.venv-win\Scripts\mlflow.exe server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --serve-artifacts --host 127.0.0.1 --port 5001 --workers 1
```

Le terminal reste occupé : c'est normal. Le premier démarrage peut prendre un peu de temps. Ouvrir ensuite **http://127.0.0.1:5001** et l'expérience `ai4i-failure-detection`.
Si le serveur écoute déjà sur ce port, utiliser l'instance existante au lieu de lancer une seconde copie.

Montrer la liste des runs : `baseline-prior`, les deux régressions logistiques et les deux forêts aléatoires. Ouvrir `rf-standard-mt` et montrer les paramètres visibles (variables, graine, découpage, cinq plis), puis les métriques de validation. Les captures de secours sont dans `asset/captures_mlflow/` si l'interface tarde à s'afficher.

**À dire :** « Les runs gardent les paramètres, les métriques et les artefacts. Plusieurs runs `baseline-prior` correspondent à des exécutions répétées, pas à de nouveaux modèles. »

## 5. Comparer les modèles (2 min)

Dans le **terminal 2**, définir l'URL de suivi et comparer les runs présents sur le serveur Windows :

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5001"
.\.venv-win\Scripts\python.exe -m src.compare --reports-dir reports/windows
Import-Csv reports/windows/validation.csv | Format-Table name,cv_average_precision_mean,cv_precision_mean,cv_recall_mean -AutoSize
```

Montrer `reports/windows/selection.json` et la figure lisible `asset/graphiques/comparaison_average_precision.pdf`. La forêt aléatoire standard est retenue avec une Average Precision moyenne de **0,777846**. La référence obtient **0,033875**.

**Précision à dire :** les identifiants des runs Windows diffèrent de ceux du rapport historique. Certaines métriques d'autres variantes, notamment la forêt équilibrée, diffèrent également. Le graphique du rapport représente les résultats historiques de `reports/validation.csv` ; la commande filmée produit ceux de `reports/windows/validation.csv`. Ne pas les présenter comme un seul tableau de résultats.

Ne pas lancer `src.compare` sans `--reports-dir reports/windows` : `reports/final_evaluation.json` est lié à l'ancienne sélection.

## 6. Présenter l'évaluation finale historique (1 à 2 min)

Afficher sans modifier :

```powershell
Get-Content reports/final_evaluation.json
```

Montrer aussi `asset/graphiques/matrice_confusion_finale.pdf` et le rapport PDF. Expliquer que le modèle choisi a été réentraîné sur les 8 000 observations de développement puis évalué **une fois** sur les 2 000 observations de test : Average Precision **0,782222**, précision **0,90**, rappel **0,529412**, **4** fausses alertes et **32** pannes manquées.

Pour montrer la reprise sans nouvelle évaluation, on peut exécuter :

```powershell
.\.venv-win\Scripts\python.exe -m src.finalize
```

Cette commande réutilise `reports/final_evaluation.json`. L'avertissement « run final absent du serveur MLflow actuel » indique que le run historique n'est pas disponible dans la base Windows actuelle. **Cette commande ne réentraîne pas le modèle et ne réévalue pas le test.** Ne pas utiliser `--reports-dir reports/windows` avec `src.finalize` pour cette vidéo : cela démarrerait une nouvelle évaluation du jeu de test.

## 7. Montrer le code, les tests et les limites (1 à 2 min)

Dans l'éditeur, montrer rapidement :

- `src/models.py` : pipelines de prétraitement et modèles ;
- `src/train.py` : journalisation des runs et validation croisée ;
- `src/compare.py` : sélection sur la validation ;
- `src/finalize.py` : sauvegarde, verrou compatible Windows et reprise sans double évaluation.

Exécuter :

```powershell
.\.venv-win\Scripts\python.exe -m unittest discover -s tests -v
```

Les **six tests** doivent passer. Montrer le rapport PDF à jour : `livrable/Rapport_AI4I_MLflow_SAID_TAMZIRT_maj.pdf`. La version sans `_maj` peut être plus ancienne si elle était ouverte pendant la compilation.

**Limites à expliquer honnêtement :** le jeu AI4I est synthétique ; le seuil de décision 0,5 n'a pas été optimisé selon un coût métier ; 32 pannes sur 68 restent manquées sur le test. Le modèle historique sauvegardé et son run final ne sont pas disponibles sur le serveur Windows actuel. La commande `src.demo` et le rechargement par l'URI historique ne doivent donc pas être filmés comme une démonstration réussie sur ce poste. Le rechargement historique est décrit dans le rapport et nécessite les artefacts du serveur qui l'a produit.

## 8. Terminer la vidéo

Conclure en distinguant : **ce qui est montré en direct sous Windows** (protocole, runs MLflow, comparaison, reprise du rapport final, tests) et **les résultats historiques documentés** (évaluation finale et modèle sauvegardé). Rappeler le compromis : très peu de fausses alertes, mais un rappel d'environ 53 % au seuil 0,5.

Après l'enregistrement, revenir au terminal 1 et arrêter MLflow avec **Ctrl+C**.
