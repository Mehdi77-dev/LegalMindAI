# Conducteur vidéo et checklist de remise

## Informations à compléter avant la remise

- **Membres :** Mahdi El Meskini et Saad Eddine Idhaissoun.
- **Groupe :** 5.
- **Représentant :** Mahdi El Meskini.
- **Lien externe de la vidéo :** [À COMPLÉTER — LIEN EXTERNE DE LA VIDÉO].
- **Contributions individuelles :** à renseigner par chaque membre selon son travail réel. Aucune répartition individuelle n’est attestée ici.
- **Durée maximale :** à confirmer auprès des consignes du professeur ; elle n’est pas indiquée dans les informations reçues.

## Conducteur proposé pour deux intervenants

La répartition ci-dessous organise la parole pour équilibrer la vidéo ; elle ne décrit pas qui a réalisé telle partie du projet. Les deux membres enregistrent leur propre voix. Les phrases sont adaptables et ne doivent être dites que si l’écran montre effectivement le résultat annoncé.

### 1. Ouverture — Mahdi El Meskini

**À dire :** « Nous présentons LegalMind AI, un prototype académique d’assistant documentaire consacré à une partie du droit marocain. L’objectif est de retrouver les passages pertinents, de produire une réponse avec provenance et de signaler les limites du corpus. Ce système ne remplace pas un juriste et ne constitue pas un conseil juridique. »

**À l’écran :** titre du dépôt, objectif et périmètre.

**Transition :** « Saad va présenter les documents et la chaîne de recherche. »

### 2. Corpus et préparation — Saad Eddine Idhaissoun

**À dire :** « Le corpus candidat contient 2 150 articles. 1 944 articles sont éligibles à la recherche et 206 articles issus de l’OCR restent exclus. Le corpus utilisé couvre le droit du travail et les obligations et contrats. »

**À l’écran :** carte du dataset ou manifestes, sans ouvrir de données personnelles.

**Transition :** « Mahdi explique comment une question devient une recherche puis une réponse. »

### 3. Architecture et modèles — Mahdi El Meskini

**À dire :** « Une question libre est encodée avec BGE-M3, recherchée dans FAISS, puis les passages retenus sont transmis à Qwen2.5-3B-Instruct avec le prompt P0 et des contrôles de publication. Nous utilisons des modèles préentraînés : aucun entraînement from scratch ni fine-tuning n’a été réalisé. »

**À l’écran :** schéma question → encodage → FAISS → passages → génération → contrôles.

**Transition :** « Passons à une exécution interactive réelle dans le notebook Colab. »

### 4. Question libre et sources — Saad Eddine Idhaissoun

**À dire :** « Je saisis maintenant une question libre. Nous attendons l’exécution réelle du pipeline, puis nous lisons la décision, la réponse effectivement affichée et les passages récupérés. »

**À l’écran :** notebook `notebooks/16_legalmind_interactive_colab_demo.ipynb`, question saisie, résultat réel, sources et pages disponibles.

**À commenter après observation :** « Voici les sources que le système a réellement présentées. Leur présence et une citation structurellement résolue ne prouvent pas, à elles seules, que chaque affirmation est juridiquement soutenue. »

**Note de tournage :** si l’initialisation échoue ou si une erreur technique apparaît, la montrer comme telle. Ne pas remplacer la sortie par une réponse archivée et ne pas annoncer que le smoke test a réussi sans réussite constatée.

### 5. Hors périmètre — Mahdi El Meskini

**À dire :** « Nous posons une question qui porte explicitement sur un domaine absent du corpus éligible. Nous observons le résultat effectivement renvoyé : abstention, clarification, réponse ou erreur. Nous ne présumons pas à l’avance de la décision. »

**À l’écran :** question hors périmètre et décision réellement obtenue.

**Transition :** « Saad résume maintenant l’évaluation finale et ses limites. »

### 6. Résultats Phase 7 — Saad Eddine Idhaissoun

**À dire :** « L’évaluation gelée a porté sur 36 questions, dont 30 couvertes et 6 hors périmètre. BGE-M3 a obtenu MRR 0,9500, Recall@5 0,9833 et nDCG@10 0,9502 par rapport aux références candidates. Les 105 générations tentées ont réussi techniquement ; trois lignes guarded ont été bloquées avant génération. »

**À l’écran :** chiffres du rapport `reports/phase07_final_evaluation_report.md`.

**À ajouter :** « Ces métriques de retrieval ne sont pas une mesure d’exactitude juridique. Les références sont candidates/pending, et des erreurs de fond ont été observées dans des réponses pourtant publiables. »

### 7. Contributions personnelles — les deux membres

**Mahdi :** « Ma contribution personnelle a porté sur [à compléter par Mahdi selon le travail réellement effectué]. »

**Saad :** « Ma contribution personnelle a porté sur [à compléter par Saad selon le travail réellement effectué]. »

Ne pas laisser les crochets dans l’enregistrement final et ne pas reprendre une attribution non confirmée.

### 8. Limites et conclusion — les deux membres

**À dire :** « Le corpus est partiel, les textes peuvent ne pas être à jour, et les contrôles de citation sont structurels plutôt qu’une validation juridique complète. La démonstration s’exécute dans Colab ; React et FastAPI restent séparés, sans inférence distante configurée. »

**Clôture possible :** « LegalMind AI illustre une chaîne RAG reproductible et ses limites. Le prototype doit être vérifié contre les sources officielles avant tout usage juridique. »

## Checklist de tournage

- [ ] La démonstration Colab avec question libre a réellement été exécutée ; garder l’état exact, y compris erreurs ou sorties imparfaites.
- [ ] Le texte et les sources sont lisibles à l’écran ; les passages affichés correspondent aux traces de la session.
- [ ] La question hors périmètre et sa décision sont montrées telles qu’observées, sans annoncer un refus avant qu’il se produise.
- [ ] Le microphone est audible ; les deux membres interviennent et expliquent leur contribution personnelle réelle.
- [ ] Aucun secret, jeton, chemin privé ou donnée personnelle inutile n’est visible.
- [ ] Le notebook exécuté est conservé via **File → Save a copy in Drive**.
- [ ] Le ZIP de traces Colab est téléchargé et archivé de manière appropriée ; il peut contenir les questions et réponses de démonstration.
- [ ] La vidéo est déposée sur un espace externe autorisé, pas téléversée directement dans Classroom.
- [ ] Le lien a été testé en navigation privée, sans authentification ni demande d’autorisation.
- [ ] Le lien externe est inscrit dans le README ; le groupe 5 et le représentant Mahdi El Meskini y figurent ; les contributions personnelles sont complétées.
- [ ] La durée maximale est vérifiée dans les consignes du cours avant enregistrement final.

## Checklist du dossier de remise

- [ ] Dossier et ZIP générés par `scripts/76_build_academic_submission.ps1`.
- [ ] Inventaire des chemins, tailles et SHA-256 présent ; taille totale examinée.
- [ ] Sources, configurations, dépendances, notebooks source, tests, documentation et ressources retrieval nécessaires sont présents.
- [ ] `.venv`, `node_modules`, caches, secrets, poids téléchargés, sauvegardes de rollback et anciennes archives Colab ne sont pas inclus.
- [ ] Le README ne présente pas React/FastAPI comme connecté à l’inférence.
- [ ] Le rapport Phase 7 est inclus avec les limites et le statut candidate/pending.
- [ ] Aucun dépôt ou partage n’est effectué avant vérification finale par l’équipe.

La remise ne doit pas être marquée prête à déposer tant que la démonstration réelle, les contributions, le lien vidéo et ses permissions ne sont pas vérifiés.
