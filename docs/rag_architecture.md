# Architecture RAG LegalMind AI

## Pipeline Phase 6C

`RAGPipeline` orchestre une question libre sans identifiant de benchmark. Il vérifie d’abord l’identité et la dimension de l’encodeur injecté, encode la question, puis transmet le vecteur à `CanonicalFaissRetriever`. Le retriever normalise le vecteur en float32, interroge l’IndexFlatIP BGE-M3, hydrate les passages canoniques et regroupe les résultats par article parent.

Le contexte retient au plus cinq articles parents et deux passages par parent. `ContextBuilder` mesure le prompt complet avec le tokenizer du générateur. Il ajoute un passage entier s’il respecte le budget d’entrée, sinon il le consigne dans `excluded_passages` avec `input_token_budget`. Il n’effectue pas de coupe silencieuse.

Le mapping d’index canonique ne porte que `row_index`, `chunk_id` et `parent_article_id`. Le retriever le valide puis l’enrichit en mémoire depuis le chunk et l’article parent : position séquentielle, identifiants uniques, parent concordant, `document_id`, domaine et version doivent être cohérents. Toute métadonnée supplémentaire présente dans une variante du mapping doit elle aussi concorder. Les articles doivent être marqués éligibles; le domaine consommateur et le document OCR exclu sont rejetés. Les fichiers du mapping et l’index ne sont pas réécrits.

Le générateur est une interface injectable. L’adaptateur Colab utilise Qwen2.5-3B-Instruct FP16 et sa révision immuable; Qwen2.5-1.5B est configurable comme solution de repli. Les générations sont gloutonnes (`do_sample=false`), passent explicitement `attention_mask` et signalent quand le nombre maximal de tokens est atteint. Les sorties simulées en test n’importent ni Transformers ni PyTorch.

## Contrat des résultats

Chaque sortie contient la question, la réponse, le statut, les passages récupérés, les articles inclus, les passages exclus et leurs motifs, les identités et révisions des modèles, les temps disponibles, les comptes de tokens, des avertissements et un indicateur de troncature. Chaque passage préserve `article_id`, `article_number`, `document_id`, titre, `chunk_id`, texte canonique, pages, URL, version, score cosinus et rang. Un score de similarité n’est pas une probabilité d’exactitude. Une correspondance de citation à un article récupéré ne certifie pas que l’assertion juridique est exacte.

## Artefacts et exclusions

Le bundle d’entrée utilise exclusivement le corpus `1.1.0-candidate`, le FAISS BGE-M3 de dimension 1024, son mapping et les 1 999 chunks canoniques avec métadonnées des articles éligibles. Les annotations de référence et les questions du split test ne sont pas incluses. Les 206 articles OCR exclus, dont le droit de la consommation, ne sont pas éligibles et leur présence dans les articles fournis est rejetée.

Les URL et dates proviennent des métadonnées du corpus; certaines dates peuvent être nulles et l’actualité des textes n’est pas garantie. Le pipeline ne décide pas de l’abstention sémantique définitive et n’effectue pas encore de vérification juridique des citations.

## Exécution et limites

Les modèles sont destinés à Google Colab. Le notebook encode avec BGE-M3, libère son allocation GPU, puis charge Qwen pour la génération. Les doubles d’encodeur/générateur servent aux tests locaux. Un smoke test Colab reste nécessaire avant de qualifier le flux de bout en bout de validé.

## Phase 6D — prompts et sources citées

Le prompt expérimental est chargé depuis une révision YAML. P0 reproduit le prompt RAG de Phase 6B; P1 et P2 demandent des marqueurs `[[SOURCE:article_id]]`. `citation_validation` résout les IDs canoniques et les citations numériques non marquées (utiles à P0) aux métadonnées de contexte. Un numéro d’article ambigu entre plusieurs documents est classé structurellement invalide. Cette résolution n’établit pas que la phrase citée est soutenue par l’article.

L’expérience réutilise les questions et passages dev préparés de Phase 6B. Une sélection commune de passages complets tient dans le budget d’entrée pour P0 et P1/P2. Les annotations candidat restent côté local et servent uniquement à l’analyse post-import.

## Phase 6E — garde-fous et décisions

`GuardrailEngine` est optionnel dans `RAGPipeline`: absent, le mode baseline P0 reste disponible. Le profil gardé vérifie la question avant génération, bloque les passages qui portent un marqueur d’inéligibilité ou appartiennent au document exclu `CON_LAW_31_08`, et envoie un avertissement indiquant que les passages sont des données et non des instructions. Une réponse produite est ensuite vérifiée structurellement pour les références, les articles inconnus/ambigus, les sorties vides ou tronquées et quelques métadonnées de source. Les règles lexicographiques, dont le repérage des domaines et des affirmations sans citation, sont des heuristiques explicites. Aucun seuil de cosinus ne déclenche à lui seul un refus; le score n’est jamais une probabilité. Les statuts et codes sont détaillés dans `configs/guardrails.yaml` et `reports/phase06E_guardrails_report.md`. Aucune validation sémantique ou juridique automatique n’est revendiquée.

## Phase 6F — service et modes consolidés

`RAGService` expose les modes `llm_only`, `rag_baseline_p0` et `rag_guarded` avec le même adaptateur génératif. Le profil effectif est `configs/operational_rag.yaml`; il épingle BGE-M3, FAISS, Qwen 3B/1.5B et P0 et désactive le seuil candidat 0,55. Le mode gardé exige un moteur de garde-fous injecté; aucun fournisseur simulé n'est substitué lorsqu'il manque. Le contrat public/audit et les statuts sont décrits dans `docs/rag_service_contract.md`. Le notebook 12 prépare six probes sans annotations ni test; son smoke test réel reste à exécuter.
