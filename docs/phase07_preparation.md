# Phase 7 — évaluation finale préparée

La Phase 7 est préparée comme évaluation finale préenregistrée du retrieval et de la génération. Le test n'a pas été ouvert dans le cadre de cette préparation. L'état du gel reste pending jusqu'au préflight PowerShell unique et à la création du manifeste de gel.

Le protocole effectif est `configs/phase07_frozen_protocol.yaml`; l'exécution complète est décrite dans `docs/phase07_execution_guide.md`. Les détails de l'implémentation et les limites sont dans `reports/phase07_preparation_report.md`.

L'inventaire retrieval est limité aux treize méthodes déjà reproductibles : BM25, E5 Small, E5 Base, BGE-M3 et leurs neuf variantes RRF (`k=10,30,60`). Aucun reranker, expansion de requête ou filtre nouveau ne sera ajouté à cette phase. Les métriques utilisent des articles parents distincts; OOS est rapporté séparément; un article non annoté n'est pas réputé non pertinent.

Pour la génération, les conditions préenregistrées sont LLM seul, RAG baseline, RAG gardé. Elles utilisent Qwen2.5-3B-Instruct à la révision retenue, P0, FP16 Colab, entrée 2 048 tokens, maximum 512 nouveaux tokens et décodage greedy. Les gardes publication v2 peuvent arrêter une requête avant génération. Les refus ne sont pas des temps de génération nuls. Aucune autorisation de publication ne vaut exactitude juridique.

Le bundle Colab exclut jugements, articles attendus, réponses de référence, labels answerable/OOS et décisions humaines. Les annotations restent locales et pending en l'absence d'une revue humaine documentée. Une éventuelle analyse finale doit être rapportée comme mesure contre références candidates/non exhaustives, sans prétendre à une validation juridique.

Notebook, scripts, ZIP attendus et toutes commandes : `docs/phase07_execution_guide.md`. La commande qui exécute les validations locales et crée conditionnellement le manifeste de gel est `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\71_phase07_preflight_freeze.ps1`. Aucun bundle test ne peut être préparé avant réussite de cette commande et confirmation distincte.
