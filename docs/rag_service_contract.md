# Contrat du service RAG intégré

`src.generation.rag_service.RAGService` expose une méthode synchrone `run(question, mode)`. Les modes autorisés sont `llm_only`, `rag_baseline_p0` et `rag_guarded`. Un mode inconnu est rejeté; `rag_guarded` exige explicitement un `GuardrailEngine`. Sans fournisseur génératif, le statut est `generator_unavailable`; aucune réponse fictive n'est créée.

## Contrat de réponse

La sortie a `schema_version`, `mode`, `public` et `audit`. `public` contient `status`, texte éventuellement publiable, citations/sources structurellement résolues, avertissements et limites. `audit` conserve question, texte brut, passages récupérés, articles inclus, exclusions et motifs, décisions pré/post, audit des citations, latences, tokens, modèles/révisions et troncature.

Les réponses tronquées et celles bloquées pour citation invalide ne sont pas publiées dans `public.answer`, mais restent conservées dans l'audit. Le mode P0 baseline expose à des fins d'expérience la sortie brute et seulement les citations structurellement résolues. Une réponse structurée non vide n'est pas une validation juridique.

Les sources publiques sont hydratées depuis les métadonnées des passages : article et numéro, document, pages, URL, version, chunk et score. L'audit interne doit être conservé dans un canal contrôlé séparé de la réponse destinée à l'utilisateur.

## Modes contrôlés

- A `llm_only`: même Qwen/révision/P0/décodage, sans passage ni provenance; mode expérimental.
- B `rag_baseline_p0`: retrieval dynamique BGE-M3/FAISS et P0, garde-fous additionnels désactivés.
- C `rag_guarded`: mêmes versions et budget, garde-fous activés. Le contexte reçoit aussi une instruction de traitement des passages comme données non fiables; ce changement de prompt est à signaler dans toute comparaison B/C.

Le profil est `configs/operational_rag.yaml`. Il maintient le seuil cosinus 0,55 comme candidat désactivé, et ne définit aucune probabilité de confiance juridique.
