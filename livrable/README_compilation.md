# Compilation du rapport

Le source est `livrable/Rapport_AI4I_MLflow_SAID_TAMZIRT.tex`. Les illustrations sont dans `asset/` ; les captures sélectionnées proviennent des fichiers originaux de `asset2/` et sont copiées dans `asset/captures_mlflow/`. Les résultats exacts sont dans `reports/validation.csv`, `reports/selection.json` et `reports/final_evaluation.json`.

Le PDF le plus récent est `Rapport_AI4I_MLflow_SAID_TAMZIRT_maj.pdf`. Le fichier sans `_maj` était ouvert pendant la dernière compilation et Windows a empêché son remplacement. Une fois ce fichier fermé, depuis `livrable/` :

```powershell
Copy-Item .\Rapport_AI4I_MLflow_SAID_TAMZIRT_maj.pdf .\Rapport_AI4I_MLflow_SAID_TAMZIRT.pdf -Force
```

Le doublon `_maj` pourra alors être supprimé.

## Compiler sous Windows

Depuis `livrable/`, avec MiKTeX initialisé :

Le dossier `build/` est conservé vide dans Git ; ses sorties de compilation sont ignorées.

```powershell
lualatex -interaction=nonstopmode -halt-on-error -jobname=rapport_final -output-directory=build Rapport_AI4I_MLflow_SAID_TAMZIRT.tex
lualatex -interaction=nonstopmode -halt-on-error -jobname=rapport_final -output-directory=build Rapport_AI4I_MLflow_SAID_TAMZIRT.tex
lualatex -interaction=nonstopmode -halt-on-error -jobname=rapport_final -output-directory=build Rapport_AI4I_MLflow_SAID_TAMZIRT.tex
Copy-Item build/rapport_final.pdf ./Rapport_AI4I_MLflow_SAID_TAMZIRT.pdf
```

Trois passes ont été nécessaires pour stabiliser la table des matières et les références. Cette révision a été compilée avec LuaLaTeX et les 19 pages ont été inspectées visuellement. `latexmk` requiert Perl, qui n'est pas installé sur ce poste. MiKTeX doit pouvoir écrire dans ses dossiers utilisateur lors de sa première initialisation.

## Images retenues

- `asset/captures_mlflow/liste_runs.png` : liste des cinq candidats terminés.
- `asset/captures_mlflow/parametres_rf_standard.png` : paramètres visibles du run retenu.
- `asset/captures_mlflow/comparaison_runs.png` : conservée comme preuve complémentaire ; non insérée, car ses libellés seraient trop petits sur une page A4.
- Les quatre captures de barres isolées sont redondantes avec le tableau et les figures vectorielles.
- Les images de répartition, comparaison et matrice de confusion sont présentées sous forme vectorielle depuis `asset/graphiques/`, avec les valeurs des fichiers `reports/`.

Les captures disponibles ne montrent pas l'évaluation finale dans MLflow ni la fiche du modèle sauvegardé. Le rapport cite donc les fichiers de résultats pour ces éléments sans attribuer cette preuve aux captures.

## Reproductibilité

L'annexe du rapport donne les commandes PowerShell de consultation et d'entraînement. `src.finalize` utilise maintenant un verrou Windows (`msvcrt`) ou Unix (`fcntl`), vérifié par les tests. Le dossier `reports/windows/` contient une sélection récente, mais le test final historique est lié à un autre identifiant de run : ne lancez pas une nouvelle finalisation sur ce dossier pour « corriger » ce conflit.
