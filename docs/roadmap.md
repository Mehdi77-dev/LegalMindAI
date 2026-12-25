# Roadmap LegalMind AI

## État des phases

| Phase | Périmètre | État documenté |
|---|---|---|
| 1–4 | Initialisation, collecte, structuration, prétraitement et EDA | Réalisées selon les rapports du projet. |
| 5 | Embeddings, FAISS, recherche sémantique, BM25/RRF et protocole retrieval | Réalisée techniquement ; références candidates et limites d’annotation conservées. |
| 6A–6F | Étude LLM, pilotes, pipeline RAG, prompts, garde-fous et intégration | Réalisées techniquement, avec les limites consignées dans `reports/phase06_final_report.md`. |
| 6G | Diagnostic et amélioration générative expérimentale | Pilotes dev et réévaluations réalisés ; les annotations restent pending et la revue est assistée. G1 n’a pas été promu automatiquement. |
| 7 | Évaluation finale gelée retrieval/génération | Exécutée et analysée : 36 questions test, 468 traces retrieval, 108 lignes de conditions, 105 générations réussies et trois blocages avant génération. Références candidates, sans validation juridique humaine. Voir `reports/phase07_final_evaluation_report.md`. |
| 8 | Démonstration et remise académique | Notebook Colab, préflight et dossier de remise préparés. Bundle local, exécution Colab réelle, enregistrement vidéo et partage restent à confirmer. React/FastAPI restent séparés, sans endpoint d’inférence configuré. |

## Phase 8 — démonstration et livraison

- Démonstration prévue dans `notebooks/16_legalmind_interactive_colab_demo.ipynb`, sur de nouvelles questions saisies librement. Le service de livraison Phase 6G.6 est réutilisé ; aucune réponse archivée n’est montrée comme une nouvelle génération.
- La commande `scripts/75_prepare_interactive_colab_demo.ps1` effectue les contrôles ciblés puis prépare `artifacts/colab/legalmind_interactive_demo_input_bundle.zip`. Ce ZIP et l’exécution du notebook ne sont pas déclarés prêts/réussis avant les sorties réelles de la commande et de Colab.
- La configuration vise BGE-M3 en RAM CPU Colab et Qwen 3B FP16 sur GPU. Le GPU et la mémoire disponibles ne sont pas garantis ; aucun modèle lourd n’est chargé sur le PC Windows.
- Le ZIP de sortie Colab attendu est `legalmind_interactive_demo_output_bundle.zip`. Il doit conserver séparément réponses brutes et affichées, décisions, sources, mesures disponibles et erreurs.
- React/Vite et FastAPI restent une piste locale distincte. Le navigateur n’est pas connecté au runtime Colab et une inférence distante n’est pas configurée. Sans endpoint réel, l’API signale l’indisponibilité.
- `scripts/76_build_academic_submission.ps1` assemble une copie du code, des configurations, dépendances, notebooks sources, documentation, corpus structuré et artefacts retrieval nécessaires, puis produit un inventaire et un ZIP de remise. Il exclut notamment les environnements, caches, secrets, poids et archives Colab historiques.
- Les noms confirmés sont Mahdi El Meskini et Saad Eddine Idhaissoun. Les contributions individuelles, le groupe et son représentant restent à renseigner par l’équipe.
- La vidéo doit être hébergée à l’extérieur de Classroom, avec un lien sans demande d’autorisation. Le lien et la validation du partage restent à faire ; la durée maximale n’est pas connue.

Voir [le guide Phase 8](phase08_demo.md), [le conducteur et la checklist](video_and_submission_checklist.md), puis [le README](../README.md) pour les commandes et les limites.
