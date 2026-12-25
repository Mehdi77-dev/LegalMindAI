# Phase 8 — guide de démonstration

## Démonstration prévue : notebook interactif Colab

La démo générative prévue se fait directement dans [notebooks/16_legalmind_interactive_colab_demo.ipynb](../notebooks/16_legalmind_interactive_colab_demo.ipynb). Elle réutilise `Phase06G6DeliveryService` et les artefacts versionnés ; elle ne passe pas par l’API FastAPI ni par React. Aucun endpoint distant ou public n’est configuré.

**Statut : préparée, exécution Colab réelle non confirmée dans cette livraison.** Les tests avec doubles, s’ils sont exécutés, ne remplacent pas un chargement réel des deux modèles ni une génération interactive.

La présence du notebook ne signifie pas que le bundle a été préparé ou que Colab a été exécuté. La commande locale ci-dessous est le préflight à lancer depuis PowerShell ; elle ne charge aucun modèle :

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\75_prepare_interactive_colab_demo.ps1
```

Si et seulement si la commande réussit, elle crée `artifacts/colab/legalmind_interactive_demo_input_bundle.zip` et affiche son SHA-256. Dans Colab, sélectionner le notebook, exécuter **A** (environnement), **B** (dépendances), effectuer le redémarrage runtime explicitement demandé, puis **D** (imports et versions), **E** (upload du ZIP), **F** (intégrité et extraction), **G** (initialisation unique), **H/I** (questions libres, répétables sans rechargement), et **J** (export). La cellule facultative de libération n’est à lancer qu’après l’export. Le ZIP de sortie attendu est `legalmind_interactive_demo_output_bundle.zip`.

Après un redémarrage du runtime, reprendre à **D** : cette cellule importe de nouveau les modules nécessaires et ne dépend pas des variables de l’ancien runtime. Les cellules H/I ne réinstallent pas les dépendances et ne rechargent pas les modèles.

Pour une nouvelle machine Windows, le préflight local a besoin de Python 3.11 et des seules dépendances de `requirements-demo-preparation.txt` (NumPy, FAISS CPU, PyYAML et pytest). Les étapes exactes de création conditionnelle de `.venv`, d’installation et d’arrêt sur erreur sont dans la section **Préparation locale depuis une machine vierge** du README. Le notebook installe séparément ses dépendances d’inférence dans Colab ; `requirements-inference.txt` n’est pas à installer sur Windows.

Avant le premier chargement de modèle, le notebook contrôle le GPU (T4 visé, attribution non garantie), la mémoire disponible, les versions effectives, les empreintes du ZIP, les SHA déclarés par la candidate, le corpus éligible, l’index/mapping et les imports locaux depuis l’extraction. BGE-M3 est placé sur le CPU Colab et Qwen 3B FP16 sur le GPU pour garder une session réutilisable ; cette stratégie et les générations libres restent à valider dans une exécution réelle. Les seuils RAM/VRAM sont des précontrôles et ne garantissent pas l’absence d’OOM. Si un prérequis manque, le notebook s’arrête avec une erreur. Il ne remplace pas le modèle, ne quantifie pas et ne passe pas silencieusement sur CPU.

Chaque tour appelle le service avec le texte saisi. La trace checkpointée conserve la réponse brute, la décision et le texte réellement affiché séparément, ainsi que les passages, citations, latences et diagnostics disponibles. Les passages récupérés mais non transmis au générateur sont identifiés comme tels. Une citation résolue structurellement ne prouve pas le soutien juridique de l’affirmation.

La démonstration est temporaire et interactive dans Colab ; elle ne crée pas d’hébergement, d’endpoint ou de tunnel. Les réponses peuvent être imparfaites, le corpus est partiel et les textes peuvent ne pas être à jour. Garder le ZIP de sortie privé et utiliser **File → Save a copy in Drive** pour conserver le notebook avec ses sorties.

## React/FastAPI conservés séparément

React et FastAPI restent une interface et une API locales distinctes. Elles ne sont pas connectées au runtime Colab et aucune URL privée d’inférence n’est configurée. Les instructions HTTP ci-dessous décrivent ce contrat séparé ; elles ne permettent pas une génération réelle tant qu’un endpoint autorisé compatible n’existe pas.

## Contrat de service

L’application locale est une couche de présentation et ne réimplémente ni le retrieval ni la génération. Son upstream doit appeler le service candidat Phase 6G.6 avec les modèles, index, prompt P0, budget de 512 tokens et politique de publication gelés. Le service amont doit accepter `POST /api/qa` avec `{"question":"…"}` et retourner l’enveloppe de service existante :

```json
{
  "schema_version": "phase06g6_delivery_v1",
  "public": {
    "status": "answered | partial_answer | clarification_required | insufficient_context | out_of_scope | invalid_citations | truncated_response",
    "answer": "Texte réellement affichable, ou abstention/clarification",
    "display_kind": "…",
    "publication_allowed": true,
    "legal_answer_allowed": true,
    "sources": []
  },
  "audit": {
    "raw_response": "Sortie brute du générateur, éventuellement null",
    "guardrail_decision": {},
    "retrieved_passages": [],
    "latency_ms": {},
    "token_counts": {},
    "models": {},
    "policy_version": "phase06g6_publication_v2"
  }
}
```

Le JSON ci-dessus décrit le schéma, pas un résultat expérimental. Le frontend ne reçoit pas `audit.raw_response`. Si `LEGALMIND_TRACE_FILE` est fourni, FastAPI journalise localement le brut et le texte affiché dans des champs différents. Les traces peuvent contenir des questions sensibles ; l’écriture est désactivée par défaut.

`GET /api/health` distingue l’état de l’application de celui de l’inférence. `GET /api/ready` retourne 503 tant que le probe amont n’indique pas explicitement `inference_available: true`. `POST /api/qa` retourne 503 en l’absence d’endpoint ou en cas d’indisponibilité, 502 pour un contrat upstream invalide, et 422 pour une entrée invalide.

## Inférence et ressources

Le PC de démonstration (8 Go RAM, GPU 4 Go VRAM) n’est pas utilisé pour charger BGE-M3/Qwen. Les adaptateurs de modèle existants sont destinés à l’environnement Colab/GPU et construisent les modèles à l’initialisation. Une exécution Colab interactive n’est pas un endpoint permanent ; il faut une machine distante temporaire, autorisée, accessible depuis le backend local, qui charge le service gelé. Aucune telle machine/URL n’est configurée actuellement. Ne pas ouvrir de tunnel public ni mettre de jeton dans Git.

Variables :

| Nom | Usage |
|---|---|
| `LEGALMIND_INFERENCE_URL` | URL privée complète de `POST /api/qa`. Vide signifie indisponible. |
| `LEGALMIND_INFERENCE_HEALTH_URL` | URL facultative de probe GET, réponse JSON avec booléen `inference_available`. |
| `LEGALMIND_INFERENCE_TIMEOUT_SECONDS` | Timeout upstream, entre 1 et 600 secondes, défaut 90. |
| `LEGALMIND_INFERENCE_TOKEN` | Bearer token facultatif, fourni hors dépôt. |
| `LEGALMIND_CORS_ORIGINS` | Origines frontend autorisées, séparées par virgules. |
| `LEGALMIND_TRACE_FILE` | Trace JSONL locale facultative séparant brut/affiché. |

## Commandes Windows

```powershell
cd C:\Users\Mahdi\Desktop\iagentextprojet
.\.venv\Scripts\python.exe -m pip install -r backend\requirements-dev.txt
npm.cmd --prefix frontend install

# Seulement après réception d’une URL privée réelle :
$env:LEGALMIND_INFERENCE_URL = "https://<hote-prive>/api/qa"
$env:LEGALMIND_INFERENCE_HEALTH_URL = "https://<hote-prive>/api/health"
# $env:LEGALMIND_INFERENCE_TOKEN = "<secret-hors-Git>"

powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\run_phase08_demo.ps1
```

Le script lance FastAPI sur `127.0.0.1:8000` et Vite sur `127.0.0.1:5173`; Ctrl+C arrête le backend local. Sans URL amont, le lancement reste possible mais aucune question ne génère une réponse. Les journaux du processus backend sont écrits sous `.run/phase08/`.

Commandes de vérification :

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests\test_phase08_backend.py
.\.venv\Scripts\python.exe -m pip check
npm.cmd --prefix frontend test
npm.cmd --prefix frontend run build
```

## Démonstration

1. Question libre couverte, choisie dans le droit du travail ou les obligations/contrats, sans reprendre une référence attendue du benchmark.
2. Lire la réponse et ouvrir une source documentaire affichée.
3. Poser une question hors périmètre ; montrer l’abstention réelle renvoyée par le service.
4. Expliquer le périmètre partiel, l’incertitude sur l’actualité des textes et le statut non certifié des annotations.

Si le service distant n’est pas joignable, montrer son indisponibilité clairement. Ne pas remplacer la démonstration par une réponse sauvegardée.
