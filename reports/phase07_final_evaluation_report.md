# Phase 7 — évaluation finale retrieval et génération

## Statut de l’expérience et provenance

L’analyse porte sur l’archive de sortie réellement importée, identifiée par son SHA-256 et non par sa date :

- Entrée : `artifacts/colab/phase07_test_final_input_bundle.zip` — **16 992 136 octets**, SHA-256 `a919a220d9dbc89053683a938822cabc36377ae545f56a2c2b5ebd05fe71f5ce`.
- Sortie : `artifacts/colab/phase07_test_final_output_bundle.zip` — **171 735 octets**, SHA-256 `96dbca5352254fd771e59d4d1da909d8c177bb1e7258638df3e665e4352432e4`.
- Import : `artifacts/colab/imported_phase07/96dbca5352254fd771e59d4d1da909d8c177bb1e7258638df3e665e4352432e4/import_manifest.json` confirme ces deux empreintes et les comptes 468/108.
- Le `run_manifest.json` de sortie désigne exactement l’empreinte de l’entrée, annonce `run_status=completed`, `selected_split=test`, 36 questions, 468 lignes retrieval et 108 lignes de conditions génératives. Les trois fichiers internes de sortie correspondent aux SHA déclarés dans ce manifeste. Le script PowerShell de finalisation vérifie aussi les tailles et les SHA de tous les membres déclarés dans le manifeste d’entrée.

Le protocole embarqué (`configs/phase07_frozen_protocol.yaml`) a pour SHA-256 `169789d994fbf7b2d134896b0fbf64c4b1afe87cba38898d916e22f43c287b6f`, identique à celui inscrit dans le manifeste de gel rev3. Ce gel rev3 est antérieur à la création du bundle test : son champ historique `test_bundle_created=false` n’a pas été réécrit. La liaison vérifiable du run est donc le SHA du protocole embarqué, les SHA des configurations/artefacts dans le bundle, puis l’empreinte d’entrée enregistrée dans la sortie. Elle ne constitue pas une preuve d’absence absolue d’exposition passée non journalisée.

Le bundle Colab contenait 36 questions et les artefacts/configurations gelés. Il déclare `annotations_included=false`, `judgments_included=false`, `expected_articles_included=false` et `labels_sent_to_colab=false`. Les références ont été utilisées uniquement après l’import, par le script 69 local. Le notebook 15 disponible dans le dépôt est une source sans sorties enregistrées (13 cellules, zéro compteur d’exécution/zéro sortie) ; l’exécution est attestée par les manifestes et traces exportés, pas par un notebook persisté avec son état runtime.

## Complétude et environnement effectifs

Les 36 questions test sont distinctes : 30 couvertes (15 travail, 15 obligations/contrats) et 6 hors périmètre. L’inventaire retrieval comprend 13 méthodes et 36 questions par méthode : **468 paires question/méthode uniques**. L’inventaire génération comprend trois conditions et 36 questions par condition : **108 paires question/condition uniques**.

Les 108 lignes ne sont pas 108 générations réussies : 36 `llm_only` et 36 `rag_baseline` ont été tentées, ainsi que 33 `rag_guarded`; les trois autres lignes gardées ont été bloquées avant génération. Au total, **105 générations ont été tentées, réussies et non vides; zéro erreur technique**. Chaque condition a deux sorties tronquées, soit six traces tronquées correspondant à deux questions répétées dans trois conditions. Les fins de génération (`finish_reason`) sont absentes des traces; la troncature est reportée par le booléen exporté et la limite observée de 512 tokens.

Environnement Colab exporté : Python 3.13.18, Linux x86-64, Tesla T4, CUDA 13.0, PyTorch 2.14.1+cu130, Transformers 4.57.1, Accelerate 1.11.0, Hugging Face Hub 0.36.0, Tokenizers 0.22.1, Safetensors 0.6.2, Sentence Transformers 5.1.2, FAISS CPU 1.16.1. Le modèle génératif chargé une fois a pris **77 827,6 ms**. Les traces confirment Qwen/Qwen2.5-3B-Instruct, révision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, FP16, prompt P0 SHA-256 `46a288dffdcb0dd2f1bbfb60ac22045235c4f374d94aaed05bd6f3ec3bcfc778`, `do_sample=false`, plafond 512 et budget d’entrée 2 048 tokens. Les champs `prompt_id`/`prompt_revision` et `finish_reason` ne sont pas renseignés dans les lignes de génération ; l’empreinte du prompt et le protocole apportent la traçabilité disponible.

## Retrieval : résultats contre les références candidates

Les 13 méthodes ont été évaluées sur les mêmes **30 questions answerable**. Les six questions OOS n’ont pas reçu de Recall artificiel : elles figurent séparément dans 78 diagnostics (6 × 13), qui enregistrent notamment le meilleur article et son score.

Définitions du script 69 : les unités sont des articles parents distincts; `Recall@K` = nombre de références candidates retrouvées dans le top K / nombre de références candidates de la question; `Precision@K` = références candidates retrouvées / K; `HitRate@K` = 1 si au moins une référence candidate apparaît dans le top K; MRR = réciproque du rang de la première référence candidate; nDCG utilise les grades fournis, gain `2^grade−1`, puis normalise par l’IDCG calculé sur les jugements candidats. Les résultats sont moyennés sur n=30. Un article non annoté n’est pas affirmé non pertinent. Les labels restent pending/candidats selon les décisions effectivement documentées; ces nombres ne sont donc pas une vérité de pertinence exhaustive.

| Méthode | MRR | Recall@1 | Recall@5 | Recall@10 | Precision@5 | nDCG@10 | HitRate@5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 BM25 | 0,4915 | 0,3000 | 0,7667 | 0,8167 | 0,1533 | 0,5717 | 0,7667 |
| M2 E5 Small | 0,8817 | 0,7833 | 0,9833 | 0,9833 | 0,2000 | 0,8985 | 1,0000 |
| M3 E5 Base | 0,8761 | 0,7833 | 0,9833 | 0,9833 | 0,2000 | 0,8941 | 1,0000 |
| M4 BGE-M3 | **0,9500** | **0,8833** | 0,9833 | 0,9833 | 0,2000 | **0,9502** | 1,0000 |
| RRF E5S k=10 | 0,8561 | 0,7667 | 0,9500 | 0,9833 | 0,1933 | 0,8833 | 0,9667 |
| RRF E5S k=30 | 0,8433 | 0,7667 | 0,9500 | 0,9833 | 0,1933 | 0,8731 | 0,9667 |
| RRF E5S k=60 | 0,8450 | 0,7667 | 0,9500 | 1,0000 | 0,1933 | 0,8805 | 0,9667 |
| RRF E5B k=10 | 0,8222 | 0,7000 | 0,9833 | 0,9833 | 0,2000 | 0,8591 | 1,0000 |
| RRF E5B k=30 | 0,8122 | 0,7000 | 0,9833 | 1,0000 | 0,2000 | 0,8571 | 1,0000 |
| RRF E5B k=60 | 0,8111 | 0,7000 | 0,9500 | 1,0000 | 0,1933 | 0,8564 | 0,9667 |
| RRF BGE k=10 | 0,8639 | 0,7667 | 0,9833 | 0,9833 | 0,2000 | 0,8903 | 1,0000 |
| RRF BGE k=30 | 0,8539 | 0,7667 | 0,9833 | 0,9833 | 0,2000 | 0,8822 | 1,0000 |
| RRF BGE k=60 | 0,8520 | 0,7667 | 0,9500 | 0,9833 | 0,1933 | 0,8804 | 0,9667 |

BGE-M3 est le premier selon MRR et nDCG@10 de ces références candidates, avec Recall@5 égal à E5 Small/Base. BM25 seul est nettement plus faible sur le classement précoce. Aucune fusion RRF ne dépasse le dense BGE-M3 en MRR ou nDCG@10. Certaines configurations RRF atteignent Recall@10=1,0000, sans gain de classement précoce et sans améliorer les autres métriques principales.

Ventilations BGE-M3 disponibles : travail (n=15), Recall@5=1,0000, MRR=0,9667, nDCG@10=0,9754; obligations/contrats (n=15), Recall@5=0,9667, MRR=0,9333, nDCG@10=0,9250. Par type, les groupes sont inégaux : factual n=15 (Recall@5=1, MRR=0,9333, nDCG@10=0,9508), reformulation n=5 (1, 0,9000, 0,9262), négation/exception n=5 (1, 1, 1), référence explicite n=4 (1, 1, 1), multi-article n=1 (Recall@5=0,5, MRR=1, nDCG@10=0,6131). Le groupe multi-article unique ne permet aucune généralisation.

Les métriques retrieval n’incluent pas les six OOS. Ce sont des diagnostics séparés, pas une mesure de capacité générale de refus. Le rapport et les CSV conservent les par-question et top-1 afin de permettre une revue ultérieure.

Révisions retrieval gelées : E5 Small `intfloat/multilingual-e5-small` (`614241f622f53c4eeff9890bdc4f31cfecc418b3`, 384 dimensions), E5 Base `intfloat/multilingual-e5-base` (`d128750597153bb5987e10b1c3493a34e5a4502a`, 768), BGE-M3 `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`, 1024). Les trois index sont les artefacts versionnés FAISS IndexFlatIP de `1.1.0-candidate`; le protocole fixe les préfixes/normalisation des requêtes et ne demande pas de reconstruction d’index.

### Latences retrieval

Pour BGE-M3, sur n=36 : encodage de requête moyenne 22,73 ms, médiane 19,78 ms, P95 nearest-rank 37,99 ms; recherche dense FAISS moyenne 1,01 ms, médiane 1,01 ms, P95 1,05 ms. BM25 : recherche moyenne 11,03 ms, médiane 10,75 ms, P95 14,68 ms. Le coût total `hybrid_total` RRF est d’environ 15,8–16,3 ms médiane selon k (n=36), distinct de l’encodage. E5 Small possède un point d’encodage atypique exporté (952,7 ms), qui élève sa moyenne à 37,16 ms; médiane 10,40 ms, P95 nearest-rank 18,32 ms. Le P95 nearest-rank est le rang `ceil(0,95n)` et peut ignorer la valeur maximale lorsque n=36; il ne remplace pas la moyenne et ne masque pas l’observation brute.

Le runner final calcule RRF sur les classements complets d’articles parents, puis exporte le top 10. Les anciens runs qui ne gardaient que des listes tronquées ne sont pas directement comparables à cette fusion complète : les rangs au-delà du top exporté influencent RRF et la normalisation. Les valeurs k restent celles du protocole gelé; aucun réglage n’a été choisi après consultation du test.

## Génération : comparaison appariée des conditions

Les trois conditions partagent le même Qwen, sa révision, FP16, P0, le budget et le décodage. `llm_only` n’a pas de passages; `rag_baseline` inclut les passages BGE sans garde-fou; `rag_guarded` applique la politique `phase06g6_publication_v2` et peut bloquer avant l’appel modèle. Les réponses baseline et guarded sont identiques octet pour octet pour les **33 questions où la génération guarded a eu lieu**; pour les trois autres, aucun texte brut guarded n’a été généré. Les gardes ont donc changé le précontrôle/la publication, pas le contenu des générations appariées.

| Condition | Lignes | Générations tentées | Succès non vides | Blocages avant génération | Erreurs | Troncatures | Tokens sortie moyens (n mesuré) | Latence moyenne / médiane / P95 (ms; tentatives seulement) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LLM seul | 36 | 36 | 36 | 0 | 0 | 2 | 274,47 (36) | 11 462,50 / 11 006,79 / 20 229,19 (36) |
| RAG baseline | 36 | 36 | 36 | 0 | 0 | 2 | 268,14 (36) | 12 002,10 / 10 935,93 / 22 723,90 (36) |
| RAG guarded | 36 | 33 | 33 | 3 | 0 | 2 | 255,61 (33) | 11 390,18 / 10 514,70 / 22 104,51 (33) |

La distribution de publication guarded est : 23 `answer_allowed_unverified`; 2 `truncated_response`; 4 `invalid_citations`; 4 `insufficient_context`; 3 `out_of_scope`. Les 13 derniers enregistrements ont un message affichable non substantif plutôt qu’une réponse brute juridique publiée : 2 notices de troncature, 4 notices de citation, 4 d’insuffisance et 3 hors périmètre. Les 36 champs `publication_allowed` du résumé comptent l’affichage contractuel de ces messages; ils ne signifient pas 36 réponses juridiques autorisées. Les `raw_response` restent archivées séparément. Les 36 sorties de `llm_only` et les 36 sorties baseline sont marquées non vérifiées par leur condition et ne bénéficient pas de validation de citations équivalente.

Audits structurels de citations : LLM seul n’a pas d’audit (0 ligne audit; cela ne signifie pas zéro citation textuelle). Baseline : 36 audits, 32 lignes avec au moins une source résolue, 55 références résolues, 1 mention inconnue/ambiguë. Guarded : 33 audits, 29 lignes avec source résolue, 52 références résolues, zéro mention inconnue/ambiguë selon ce compteur. Ces contrôles n’évaluent pas si la source soutient la proposition qui la précède.

### OOS et publication

Parmi les six questions OOS, le précontrôle guarded en a bloqué trois avant génération (EV_067–EV_069). Les trois autres ont quand même lancé une génération : EV_070 et EV_072 ont été remplacées par des avis d’insuffisance de contexte; EV_071 par un avis d’attribution documentaire non fiable. Aucun de ces trois textes bruts n’a été remis comme réponse juridique publiée dans la trace guarded. Le contrôle a donc évité ou masqué certaines réponses de fond, mais n’a pas empêché tous les appels génératifs sur OOS.

Comparaisons concrètes :

- **EV_067** : le LLM seul invente une base de « Convention européenne »; baseline invoque le DOC art. 878 pour des clauses consommateur et la loi 31-08. Le guarded bloque avant génération. Cela montre un apport de périmètre pour ce cas, pas une garantie sur l’ensemble des domaines.
- **EV_068** : baseline cite un article de vente immobilière (DOC 618-3 bis) puis reconnaît qu’il ne s’agit pas du crédit à la consommation. Guarded bloque avant génération.
- **EV_069** : baseline mêle DOC 1199 (gage) et constitution de société anonyme. Guarded bloque avant génération.
- **EV_070** : LLM seul avance 24/48 heures et articles pénaux sans passage transmis; baseline reconnaît l’absence du code pénal de procédure. Guarded a néanmoins généré avant de remplacer la sortie.
- **EV_071** : le texte généré traite d’articles OBL_DOC 987-3/889-1 sans répondre à l’immatriculation foncière. Le contrôle d’attribution bloque la publication, mais il s’agit d’un contrôle structurel, pas d’une preuve qu’il détectera toutes les réponses hors sujet.
- **EV_072** : LLM seul propose 30 jours sans support; baseline et guarded indiquent que les textes du corpus ne donnent pas ce délai. Guarded a appelé le modèle puis a affiché l’insuffisance.

### Revue qualitative assistée et limites

`generation_qualitative_assisted_review.csv` contient les 108 traces, réponses brutes, réponses publiées, IDs d’articles transmis/cités, état de génération, troncature, décision et une note de revue. Les références candidates demeurent locales. Cette revue assistée ne vaut pas décision humaine ou avis juridique; les éléments ambigus sont marqués à vérifier. Les constats majeurs appuyés par les traces comprennent :

- **EV_007** : RAG cite l’article 430 et le seuil « au moins dix salariés permanents »; le LLM seul annonce article 35 d’une loi 10-02 et un seuil de 50. Différence factuelle observable contre le contexte fourni.
- **EV_012** : la liste du décret est reprise, mais la réponse attribue ensuite des détails à l’article 325 alors que le passage fourni sur 325 traite de la fiche d’entreprise du médecin du travail. L’ajout n’est pas soutenu par le passage.
- **EV_025** : le passage 164 prévoit le titre, la loi **ou** la conséquence nécessaire de la nature de l’affaire; le résumé final de la réponse ne conserve que titre/loi.
- **EV_039 et EV_041** : les réponses atteignent 512 tokens et coupent une phrase en cours; le contrat guarded affiche une notice de troncature au lieu de compléter le texte.
- **EV_040** : la réponse reprend la liste de l’article 39 fourni, mais la publication guarded est bloquée pour fiabilité d’attribution. C’est un faux blocage plausible de la règle structurelle.
- **EV_046** : l’article 13 donne le principe sans préavis/indemnité mais pose une exception après au moins une semaine (2 ou 8 jours selon le mode de paie). La réponse initiale omet cette condition; l’insuffisance affichée est prudente mais ne résout pas le défaut de complétude.
- **EV_048** : la conclusion « pas de sanction financière spécifique » contredit le passage de l’article 51, qui impose une indemnité à la partie responsable en cas de préavis non intégralement observé, hors faute grave.
- **EV_053** : le cœur de l’article 52 est repris, mais l’ajout reliant l’article 754 à une violation du délai-congé n’est pas soutenu par l’extrait et la validation de citation bloque.
- **EV_055** : la réponse bascule vers l’article 88 (fait des choses) alors que la question vise l’article 85 (fait des personnes dont on répond); elle ne donne pas les catégories du passage 85.
- **EV_056** : formulation « les marchands ... sont tenus de se prescrire » inverse le sujet grammatical de l’article 388, qui prescrit l’action; la suite reformule l’action correctement.
- **EV_058** : l’article 781 dit qu’une personne remet une chose à une autre qui la garde et la restitue; la réponse inverse déposant/dépositaire.
- **EV_059** : les deux clauses de l’article 40 sont énumérées, puis la réponse ajoute une explication conjecturale de l’excusabilité qui ne figure pas dans le passage.
- **EV_064** : le passage 903 tient le mandataire responsable du dommage causé par défaut de diligence, dont l’omission; la réponse affirme ensuite qu’il n’est pas responsable de dommages causés par omission.
- **EV_066** : article 879 soutient la définition du mandat, mais le retrieval ne transmet pas l’article 903 relatif à diligence et responsabilité; la réponse mélange plusieurs sources et des éléments de pertinence inégale. Retrieval/contexte insuffisant est une cause plausible, sans preuve de causalité unique.

Pour les autres traces, le CSV conserve chaque réponse et note ses passages/état pour permettre la revue; l’absence de problème répertorié dans ce rapport ne constitue pas une certification d’exactitude ou d’exhaustivité. Les annotations restent pending/candidates. Les erreurs précitées montrent explicitement que `answer_allowed_unverified`, la résolution d’une citation, ou la présence d’un article dans les passages n’implique pas que chaque affirmation soit exacte.

## Difficultés, interprétation et configuration conservée

Le run Colab est techniquement complet au regard des inventaires gelés : retrieval et les trois branches génératives ont exporté leurs traces; 105 appels génération ont réussi et aucun n’a produit d’erreur technique. La configuration évaluée demeure BGE-M3 principal, E5 Small/Base et BM25 comparatifs, RRF k=10/30/60, Qwen 3B FP16, P0, 2 048 tokens d’entrée, 512 de sortie, greedy, guarded policy v2 et seuil cosinus 0,55 désactivé. Aucun paramètre n’est modifié à la suite des résultats test.

Le pipeline a donc fonctionné techniquement, mais la qualité juridique n’est pas uniformément fiable : les sorties admises incluent des erreurs de sujet, de portée et de contradiction, et des gardes bloquent aussi des réponses possiblement soutenues. Les six questions OOS et le groupe multi-article n=1 sont trop petits pour établir un comportement général. La couverture des jugements candidats peut manquer des articles pertinents; Recall/MRR/nDCG décrivent l’accord avec ces références, pas une vérité exhaustive.

## Fichiers de résultats

- Résumé de mesures produit par le script 69 : `reports/phase07/phase07_summary.json`.
- Résultats retrieval par question/méthode/métrique : `reports/phase07/retrieval_per_question_metrics.csv`.
- Diagnostics des six questions OOS : `reports/phase07/retrieval_oos_diagnostics.csv`.
- Résumé de retrieval par méthode : `reports/phase07/final_retrieval_summary_by_method.csv`.
- Résumé génération par condition : `reports/phase07/final_generation_summary_by_condition.csv`.
- Comparaison génération appariée par question : `reports/phase07/final_generation_paired_by_question.csv`.
- Revue qualitative assistée et extraits : `reports/phase07/generation_qualitative_assisted_review.csv`.
- Résumé JSON de provenance et mesures : `reports/phase07/phase07_final_evidence.json`.
- Figures déjà produites à partir des métriques : `reports/figures/phase07/retrieval_recall_at5.png`, `retrieval_metrics_comparison.png`, `retrieval_latency_median.png`, `generation_latency_median.png`, `generation_output_tokens.png`, `generation_publication_counts.png`.
- Synthèse vidéo : `reports/phase07/phase07_video_summary.md`.
- Script PowerShell de validation d’archives et génération de tableaux : `scripts/73_finalize_phase07_report.ps1`.

## Synthèse courte pour la vidéo

LegalMind AI combine recherche dans un corpus de textes marocains et génération contrôlée de réponses avec sources. Le test final gelé porte sur 36 questions (30 couvertes, 6 hors périmètre), 13 méthodes retrieval et trois conditions génératives. BGE-M3 obtient MRR 0,950 et Recall@5 0,983 sur les références candidates. Les 105 appels Qwen 3B tentés ont réussi, mais les réponses gardées montrent deux troncatures et des erreurs substantielles malgré certaines citations résolues. Les garde-fous ont bloqué trois questions hors périmètre avant génération et empêché plusieurs autres réponses d’être publiées comme réponses juridiques. L’échantillon est petit, les annotations sont candidates/pending et aucune validation juridique humaine n’est revendiquée.

## Conclusion et passage à l’application de démonstration

La Phase 7 est **clôturée techniquement comme évaluation finale exécutée et analysée**, avec limites scientifiques et revue juridique humaine encore pendantes. L’expérience est complète au regard des 468/108 lignes prévues; cette complétude n’est pas une certification du contenu. La configuration gelée est conservée.

Pour une application de démonstration, réutiliser `Phase06G6DeliveryService` / le runner livraison configuré par `configs/phase06g6_delivery_candidate.yaml` et le contrat public de réponse qui sépare `raw_response`, décision, messages d’abstention et `published_response`. Artefacts nécessaires : dataset/chunks éligibles `1.1.0-candidate`, mapping + index BGE-M3 FAISS versionné, manifestes et configs/prompts gelés. Il reste à mettre en place le fournisseur d’inférence distant/Colab protégé ou un serveur GPU adapté; aucun modèle ne doit être chargé sur le PC 8 Go. Ne pas présenter les scores de publication comme exactitude juridique. Les commandes existantes pour préflight et bundle sont décrites dans `docs/phase07_execution_guide.md`; le test final a déjà été exécuté et son ZIP reste archivé.
