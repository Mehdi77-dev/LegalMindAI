# Phase 7 — guide d'exécution gelée

## Statut et garde-fous

Ce guide prépare un run final, sans l'exécuter. Le protocole est préenregistré dans `configs/phase07_frozen_protocol.yaml`. Le test ne peut être empaqueté qu'avec `--mode final_test --confirm-final-test`, après le préflight qui écrit `reports/phase07/phase07_freeze_manifest.json`. Aucun fichier d'évaluation ne part vers Colab avec les questions : l'archive contient seulement `question_id`, `question` et `split`. Les références candidates et jugements restent locaux.

Les résultats, s'ils sont calculés plus tard, devront être décrits comme une évaluation sur test avec références candidates tant que des décisions humaines réelles ne sont pas documentées. Cette procédure n'atteste pas une absence absolue d'exposition passée qui ne serait pas observable dans les journaux.

## Contrat expérimental gelé

- Corpus `1.1.0-candidate`: 1 944 articles éligibles, 1 999 chunks; les 206 articles OCR exclus restent hors retrieval.
- Retrieval: M1 BM25 (`k1=1.5`, `b=0.75`); M2 E5 Small; M3 E5 Base; M4 BGE-M3; M5–M7 RRF sur chaque dense avec `k=10,30,60`. Dense queries utilisent les révisions immuables, préfixes du protocole/modèle et normalisation L2 existante. Classement à articles parents distincts, top 10 pour métriques.
- Génération: Qwen2.5-3B-Instruct, révision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, FP16 Colab, P0, entrée 2 048 tokens, greedy (`do_sample=false`), 512 nouveaux tokens.
- Conditions: `llm_only` sans retrieval ni gardes; `rag_baseline` avec passages BGE et P0 sans gardes; `rag_guarded` mêmes passages et P0, avec politique `phase06g6_publication_v2`. Les gardes peuvent bloquer avant génération. Un tel blocage n'a pas de latence de génération égale à zéro.
- Le seuil cosinus `0.55` reste désactivé. Les 13 méthodes ne représentent pas un nouveau réglage d'hyperparamètres.

Métriques retrieval : Recall@1/3/5/10, Precision@1/3/5/10, MRR, nDCG@3/5/10 et HitRate@1/3/5/10 sur les articles parents. Les jugements incomplets sont traités comme un ensemble annoté non exhaustif; un article non annoté n'est pas automatiquement non pertinent. Les questions OOS sont décrites séparément sans Recall artificiel. Génération : comptes de succès/erreurs/vide/troncature, citations et attribution structurelles, décisions/publication, tokens et latences par étape. Les latences de génération ne portent que sur les tentatives réelles. Pas de score composite de qualité. La grille qualitative générée est en attente de revue humaine; aucune mesure automatique ne certifie le soutien juridique.

## Fichiers et archives

- Notebook Colab : `notebooks/15_phase07_final_evaluation_colab.ipynb`.
- Bundle smoke (synthétique) : `artifacts/colab/phase07_dev_smoke_input_bundle.zip`.
- Sortie smoke : `artifacts/colab/phase07_dev_smoke_output_bundle.zip`.
- Bundle final (à créer seulement après gel et décision distincte) : `artifacts/colab/phase07_test_final_input_bundle.zip`.
- Sortie finale attendue : `artifacts/colab/phase07_test_final_output_bundle.zip`.
- Import : `artifacts/colab/imported_phase07/<SHA256_SORTIE>/`.
- Analyse et graphiques futurs : `reports/phase07/` et `reports/figures/phase07/`.

Le runner consigne l'empreinte d'entrée, versions effectives, chaque réponse brute/affichée, passages récupérés et inclus, citations, décision, tokens, latences par étape et erreurs. Les checkpoints évitent les doublons. La fusion RRF est calculée sur le classement complet des articles parents de BM25 et du dense; seul le top 10 est exporté pour les métriques. Le runner vérifie les SHA du mapping et des index contre leurs manifestes, dimensions et révisions, ainsi que les comptes corpus avant toute mesure. La sortie importée est validée contre l'empreinte exacte de l'entrée.

## Ordre PowerShell

Exécuter depuis la racine du dépôt. Le préflight complet ci-dessous est l'unique exécution complète de pytest prévue avant gel. Il s'arrête au premier code d'erreur.

```powershell
Set-Location C:\Users\Mahdi\Desktop\iagentextprojet
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\71_phase07_preflight_freeze.ps1
```

Le script compile les scripts, valide syntaxiquement les notebooks 12/14/15, teste les `--help`, vérifie l'import transitif local en extraction isolée, exécute les deux auto-tests synthétiques, lance une fois `pytest -q`, puis `pip check`. Seulement après réussite de toutes ces étapes, il crée le manifeste de gel. Le préflight ne lit pas le split test. Si Python reste inaccessible, le gel reste pending jusqu'à cette commande réussie dans le PowerShell utilisateur.

Préparer et contrôler le smoke synthétique après le préflight :

```powershell
.\.venv\Scripts\python.exe scripts\67_prepare_phase07_bundle.py --mode dev_smoke
Get-FileHash artifacts\colab\phase07_dev_smoke_input_bundle.zip -Algorithm SHA256
```

Dans Colab, ouvrir le notebook 15, exécuter ses cellules dans l'ordre. La cellule d'installation doit être suivie d'un redémarrage manuel du runtime. Après redémarrage, reprendre au contrôle des versions. Charger le ZIP `dev_smoke`, effectuer uniquement le smoke synthétique et télécharger `phase07_dev_smoke_output_bundle.zip`. Il n'y a pas d'évaluation ou de score de benchmark dans cette étape.

Le test final nécessite une autorisation explicite ultérieure. Alors seulement, préparer l'entrée :

```powershell
.\.venv\Scripts\python.exe scripts\67_prepare_phase07_bundle.py --mode final_test --confirm-final-test
Get-FileHash artifacts\colab\phase07_test_final_input_bundle.zip -Algorithm SHA256
```

Dans le notebook, téléverser le bundle final, positionner explicitement `ALLOW_FINAL_TEST = True`, puis exécuter la cellule finale. Télécharger le ZIP de sortie attendu. Ne modifier ensuite ni prompt, ni paramètres, ni seuils en fonction des scores test. Toute correction technique impose de préserver ce run et de réviser le protocole avant un éventuel nouveau run.

Importer deux fois avec les mêmes archives exactes :

```powershell
$inZip = 'artifacts\colab\phase07_test_final_input_bundle.zip'
$outZip = 'artifacts\colab\phase07_test_final_output_bundle.zip'
.\.venv\Scripts\python.exe scripts\68_import_phase07_results.py --input-bundle $inZip --output-bundle $outZip --allow-final-test
.\.venv\Scripts\python.exe scripts\68_import_phase07_results.py --input-bundle $inZip --output-bundle $outZip --allow-final-test
```

La première réponse doit être `imported`, la seconde `already_imported`. Après import seulement, calculer le dossier déterministe et lancer l'analyse finale :

```powershell
$outSha = (Get-FileHash $outZip -Algorithm SHA256).Hash.ToLowerInvariant()
$importDir = Join-Path 'artifacts\colab\imported_phase07' $outSha
.\.venv\Scripts\python.exe scripts\69_analyze_phase07_results.py --import-dir $importDir --confirm-final-test-analysis
```

Cette dernière commande ouvre localement les références test et calcule les métriques; elle ne fait donc pas partie de la préparation présente. Son résultat doit inclure les comptes bruts, dénominateurs et caveat des références candidates.

## Limites connues

Le retrieval et les citations sont mesurés structurellement. L'autorisation de publication n'est ni exactitude ni validation juridique. L'OOS repose sur une politique candidate, pas une garantie. Aucun redémarrage, génération, calcul test, import ou graphique final n'est déclaré exécuté par cette préparation.

## Reprise du smoke après corrections de configuration et de retrieval

Le ZIP smoke initial était incomplet : il omettait `selected_retriever.yaml`, `selected_generator.yaml`, `rag_pipeline.yaml` et `guardrails.yaml`, pourtant déclarés par le candidat. Le notebook extrayait le ZIP sous `/content/legalmind_phase07`; la cause confirmée était l'omission des membres, pas une racine d'extraction erronée. Le smoke v1 a ensuite révélé une incompatibilité entre les clés d'ID et de texte de l'adaptateur de vecteurs gelés. Les incidents sont décrits dans `reports/phase07_smoke_bundle_correction.md` et `reports/phase07_smoke_retrieval_failure_correction.md`.

Après réussite du préflight local, préparer le ZIP distinct suivant. Le ZIP original et le manifeste de gel précédent sont conservés :

```powershell
Set-Location C:\Users\Mahdi\Desktop\iagentextprojet
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\72_finalize_phase07_smoke.ps1
```

Cette commande unique compile les modules et le notebook, vérifie l'import isolé et les configurations, exécute `pytest -q` une fois, lance `pip check`, enregistre un manifeste révisé après réussite, puis prépare le ZIP smoke v2. Elle affiche les chemins et SHA du gel et de l'entrée. Une archive identique déjà présente est réutilisée ; une archive présente mais différente provoque un arrêt sans écrasement. Le manifeste rev3 référence le gel rev2, conserve le split test fermé et documente la séparation baseline/livraison. Le préflight ne lit pas les questions test.

Pour reprendre le runtime Colab encore ouvert, ne rejouer ni l'installation ni le redémarrage. Dans le notebook 15, exécuter la cellule 6 (upload du ZIP v2), puis la cellule 7 (vérification, extraction vers une racine neuve, purge des imports locaux en cache et import du runner). Vérifier que `Runner imported from` pointe dans `/content/legalmind_phase07_corrected_v2` et examiner la mémoire GPU affichée. La cellule 7 ne garantit pas que les objets de la tentative interrompue soient encore disponibles. Exécuter ensuite la cellule 9 (smoke dev) ; la sortie est `phase07_dev_smoke_output_bundle_corrected_v2.zip`. Si `smoke_passed=false`, le smoke a échoué même si le ZIP est importable. Le test final reste fermé.

## Résultat final exécuté

Le run final a depuis été exécuté et importé. Entrée SHA-256 `a919a220d9dbc89053683a938822cabc36377ae545f56a2c2b5ebd05fe71f5ce`; sortie SHA-256 `96dbca5352254fd771e59d4d1da909d8c177bb1e7258638df3e665e4352432e4`, importée sous `artifacts/colab/imported_phase07/96dbca5352254fd771e59d4d1da909d8c177bb1e7258638df3e665e4352432e4/`. Le manifeste lie le run à l'entrée exacte et confirme 36 questions, 468 traces retrieval et 108 traces de conditions. Les générations tentées sont 105, toutes réussies et non vides; les trois autres lignes sont des pré-blocages guarded. Le détail et l'interprétation se trouvent dans `reports/phase07_final_evaluation_report.md`. La génération et l'analyse test sont terminées; ce statut ne signifie ni exactitude juridique ni validation humaine des références candidates.

Les tableaux dérivés sans nouveau calcul de modèle peuvent être contrôlés/régénérés depuis les archives importées via `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/73_finalize_phase07_report.ps1`. Cette commande vérifie les SHA de l'entrée et de la sortie, les SHA internes, l'unicité des inventaires et les comptes attendus avant d'écrire les tableaux finaux et la revue assistée.
