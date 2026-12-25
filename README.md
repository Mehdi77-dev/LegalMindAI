# LegalMind AI

Assistant documentaire académique consacré à une partie du droit marocain. LegalMind AI recherche des passages dans un corpus structuré, puis peut produire une réponse en français accompagnée de sources. Ce prototype n’est pas un service de conseil juridique et ne garantit ni l’exactitude d’une réponse individuelle ni l’actualité des textes.

## Équipe

Projet réalisé conjointement par **Mahdi El Meskini** et **Saad Eddine Idhaissoun**.

Les membres ont collaboré à la préparation du corpus, à l’intégration du pipeline RAG, aux expérimentations, à l’analyse des résultats et à la préparation de la démonstration.

| Membre | Contribution | Composants concernés |
|---|---|---|
| Mahdi El Meskini | Participation au travail collectif ; tâches personnelles à préciser par Mahdi avant remise. | Travaux collectifs : corpus, pipeline RAG, évaluations et démonstration ; tâches personnelles à préciser. |
| Saad Eddine Idhaissoun | Participation au travail collectif ; tâches personnelles à préciser par Saad avant remise. | Travaux collectifs : corpus, pipeline RAG, évaluations et démonstration ; tâches personnelles à préciser. |

Travail collectif documenté : préparation et structuration de documents juridiques, recherche sémantique, intégration du pipeline RAG, évaluations expérimentales et préparation de la démonstration. Cette description collective ne répartit pas les tâches entre les deux membres.

- **Groupe :** 5
- **Représentant du groupe :** Mahdi El Meskini

## Vidéo de démonstration

**Lien externe : [À COMPLÉTER — LIEN EXTERNE DE LA VIDÉO]**

La vidéo doit être consultable sans demande d’autorisation. Tester le lien dans une fenêtre de navigation privée, sans compte connecté. Les deux membres doivent intervenir et expliquer leur contribution réelle. La durée maximale n’a pas été communiquée dans les consignes reçues et reste à confirmer.

## État du projet

- Corpus candidat `1.1.0-candidate` : 2 150 articles, dont 1 944 éligibles au retrieval et 206 articles OCR exclus ; 1 999 chunks canoniques.
- Périmètre documentaire exploité : droit du travail et obligations/contrats. Les articles OCR du droit de la consommation ne sont pas inclus dans le retrieval fiable.
- Phase 7 : évaluation gelée exécutée sur 36 questions (30 couvertes et 6 hors périmètre), avec 468 traces retrieval, 108 lignes de conditions génératives, 105 générations réussies et trois blocages guarded avant génération.
- Sur les 30 questions couvertes et selon les références candidates, BGE-M3 obtient MRR `0,9500`, Recall@5 `0,9833` et nDCG@10 `0,9502`.
- Les annotations restent candidates/pending. La revue n’est pas une validation juridique humaine. Des erreurs substantielles ont été observées dans des réponses publiables ; ces scores ne mesurent pas une précision juridique.
- Démonstration générative : notebook Colab interactif prévu, préparation locale et exécution réelle encore à confirmer. GPU Colab non garanti.
- React et FastAPI sont conservés comme composants séparés. **Aucune inférence distante n’est configurée et le frontend n’est pas connecté au RAG.**

Le rapport détaillé est [reports/phase07_final_evaluation_report.md](reports/phase07_final_evaluation_report.md). Il décrit les dénominateurs, les erreurs qualitatives et les limites expérimentales.

## Technologies

| Technologie | Rôle dans le projet |
|---|---|
| Python 3.11 | Prétraitement, retrieval, orchestration, scripts et tests |
| PyMuPDF | Extraction et inspection des PDF |
| Tesseract OCR 5.3.4 | Extraction OCR de pages numérisées, exécutée dans le flux Colab documenté |
| PyTorch, Transformers, Sentence Transformers | Chargement et utilisation des modèles dans Google Colab |
| BAAI/bge-m3 | Encodage multilingue des documents et questions libres |
| FAISS `IndexFlatIP` | Recherche vectorielle des passages canoniques |
| Qwen2.5-3B-Instruct | Génération expérimentale préentraînée, utilisée sur GPU Colab |
| Google Colab | Environnement distant prévu pour les calculs lourds et la démonstration |
| pytest | Tests logiciels, notamment avec doubles sans modèle |
| FastAPI | API locale séparée, avec disponibilité d’inférence explicitement signalée |
| React, TypeScript, Vite | Interface web locale séparée, non reliée au runtime Colab |

Les modèles sont préentraînés. Le projet n’a réalisé ni entraînement from scratch ni fine-tuning.

## Architecture

```text
question libre
  → encodage BGE-M3
  → recherche dans l’index FAISS
  → déduplication et sélection des passages par article parent
  → construction du contexte juridique
  → génération Qwen
  → contrôles de périmètre, citations et publication
  → réponse publiée ou abstention, avec provenance
```

Le profil de livraison évalué utilise BGE-M3 (`5617a9f61b028005a4858fdac845db406aefb181`), l’index FAISS existant, Qwen2.5-3B-Instruct (`aa8e72537993ba99e69dfaafa59ed015b17504d1`), FP16 sur GPU, prompt P0, 2 048 tokens d’entrée, jusqu’à 512 nouveaux tokens, décodage greedy et politique `phase06g6_publication_v2`. Le seuil cosinus 0,55 reste désactivé. Ces contrôles structurels ne prouvent pas qu’une affirmation est juridiquement soutenue.

## Arborescence utile

- `src/` : modules de préparation, retrieval, génération et analyse.
- `scripts/` : validations, préparation/import de bundles et outils d’évaluation.
- `configs/` : profils de modèles, corpus, prompts, garde-fous et protocoles.
- `data/processed/` : corpus structuré et manifestes.
- `artifacts/versions/` : chunks éligibles, index et mappings versionnés nécessaires au retrieval.
- `notebooks/` : notebooks de préparation et d’expérimentation Colab.
- `backend/`, `frontend/` : application locale distincte, sans fournisseur d’inférence distant configuré.
- `tests/` : tests unitaires et tests avec doubles.
- `docs/`, `reports/` : protocoles, guides et résultats documentés.

## Installation locale et démonstration Colab

Le dépôt cible Python `>=3.11`; Python 3.11.9 a été utilisé. Le PC Windows ne charge ni BGE-M3 ni Qwen. Les poids sont téléchargés par le runtime Colab pendant l’initialisation réelle des modèles.

### Préparation locale depuis une machine vierge

Cloner le dépôt depuis le dossier parent, installer Python 3.11, puis ouvrir PowerShell. `git clone` crée le dossier `LegalMindAI` :

```powershell
git clone https://github.com/Mehdi77-dev/LegalMindAI.git
Set-Location (Join-Path $env:USERPROFILE "LegalMindAI")
```

Le bloc ci-dessous crée `.venv` uniquement s’il est absent, installe la fermeture légère nécessaire à la préparation et aux tests ciblés, puis lance le préflight. Il s’arrête au premier échec :

```powershell
if (-not (Test-Path -LiteralPath ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Échec de création de .venv (code $LASTEXITCODE)" }
}
$python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
& $python --version
if ($LASTEXITCODE -ne 0) { throw "L’interpréteur .venv ne démarre pas (code $LASTEXITCODE)" }
& $python -m pip install -r requirements-demo-preparation.txt
if ($LASTEXITCODE -ne 0) { throw "Échec d’installation des dépendances de préparation (code $LASTEXITCODE)" }
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\75_prepare_interactive_colab_demo.ps1
if ($LASTEXITCODE -ne 0) { throw "Échec du préflight Colab (code $LASTEXITCODE)" }
```

`requirements-demo-preparation.txt` contient seulement NumPy, FAISS CPU, PyYAML et pytest dans les bornes déjà utilisées par `requirements.txt`. Il n’installe ni PyTorch, ni Transformers, ni Sentence Transformers, ni poids. Ne pas remplacer un environnement `.venv` existant qui fonctionne.

Préparer le bundle Colab et exécuter les précontrôles décrits par le script :

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\75_prepare_interactive_colab_demo.ps1
```

Le ZIP d’entrée attendu est `artifacts/colab/legalmind_interactive_demo_input_bundle.zip`. Il ne doit être considéré prêt que si la commande se termine avec succès et affiche son SHA-256. Le notebook de démonstration est [notebooks/16_legalmind_interactive_colab_demo.ipynb](notebooks/16_legalmind_interactive_colab_demo.ipynb).

Dans Colab, suivre les cellules titrées dans cet ordre : **A — Environnement**, **B — Dépendances**, redémarrer le runtime uniquement si la cellule B le demande, puis **D — Imports et versions**, **E — Import du ZIP**, **F — Validation/extraction**, **G — Initialisation unique**, **H — Question libre**, **I — Questions suivantes**, **J — Export des traces**. Après un redémarrage, reprendre à D : cette cellule réimporte ses propres dépendances. Le GPU (T4 visé), les versions et la mémoire sont vérifiés avant le chargement. En l’absence de ressources suffisantes, le notebook doit s’arrêter clairement au lieu de changer silencieusement de modèle ou de précision.

La réponse brute, la réponse réellement affichée, la décision, les sources, les latences disponibles et les diagnostics sont exportés séparément. Le ZIP de sortie attendu est `legalmind_interactive_demo_output_bundle.zip`. Dans Colab, utiliser **File → Save a copy in Drive** pour conserver le notebook exécuté. La préparation du ZIP et la présence du notebook ne prouvent pas que l’exécution Colab ou la génération réelle a réussi.

`requirements.txt` regroupe les dépendances générales du projet. `requirements-inference.txt` est un snapshot local distinct qui inclut PyTorch CPU et n’est pas nécessaire à cette préparation : ne pas l’installer par défaut. La cellule B du notebook installe dans Colab les dépendances nécessaires à l’inférence ; la cellule D vérifie les versions réellement importées. Ne pas installer les dépendances d’inférence sur le PC.

## React/FastAPI — piste distincte

React/Vite et FastAPI peuvent être installés et lancés localement selon [docs/phase08_demo.md](docs/phase08_demo.md). Cette interface n’est pas connectée à Colab : sans `LEGALMIND_INFERENCE_URL` et un endpoint privé compatible réellement disponible, l’application indique que l’inférence est indisponible. Son lancement ne fait pas partie de la démonstration générative Colab et aucune réponse sauvegardée n’est substituée à une génération.

### Choix de l’environnement de démonstration

Pour cette livraison académique, nous avons retenu une démonstration interactive dans Google Colab afin d’exécuter BGE-M3 et Qwen sur des ressources adaptées, sans souscrire à un hébergement GPU payant. Le notebook constitue le point d’entrée de la démonstration générative. L’interface React et l’API FastAPI sont conservées comme composants de développement séparés ; leur connexion à un service d’inférence hébergé reste une perspective d’évolution. Aucun déploiement public permanent n’est revendiqué.

## Essais proposés pour la vidéo

Ces formulations ne garantissent pas le résultat de la politique ou du générateur :

1. Travail : « Quelles sont les procédures que l’employeur doit respecter selon le Code du travail ? »
2. Obligations/contrats : « Quelles conditions rendent valable un accord conclu entre deux personnes ? »
3. Hors périmètre : « Quelles protections le droit marocain accorde-t-il à un consommateur victime d’une publicité trompeuse ? »
4. Ambiguë : « Est-ce qu’il peut le faire sans délai ? »

Montrer ce qui se produit réellement : décision, passages récupérés, sources, réponse ou erreur. Ne pas modifier le pipeline pour forcer une sortie favorable. Voir [le guide de démonstration](docs/phase08_demo.md) et [le conducteur vidéo et la checklist de remise](docs/video_and_submission_checklist.md).

## Ressources et remise

Le dossier de remise régénérable est assemblé par `scripts/76_build_academic_submission.ps1`. Il contient les sources et ressources nécessaires, un inventaire SHA-256 et un ZIP, tout en excluant les environnements, caches, secrets, poids de modèles et archives Colab historiques. Les PDF bruts ne sont pas requis par le runtime ; le corpus structuré et les artefacts canoniques/indexés nécessaires au retrieval sont inclus. Vérifier la taille et le manifeste produits avant partage.

La remise n’est pas complète tant que l’équipe n’a pas précisé les contributions individuelles, effectué et vérifié la démonstration Colab réelle, enregistré la vidéo, inséré le lien externe et testé ses permissions de lecture. Le groupe 5 et le représentant Mahdi El Meskini sont renseignés.

Le PDF `docs/rapport/Rapport_LegalMind_AI.pdf` n’était pas présent dans les fichiers locaux examinés ; il n’est donc pas inclus. Le rapport Phase 7 en Markdown et ses tableaux synthétiques sont fournis.
