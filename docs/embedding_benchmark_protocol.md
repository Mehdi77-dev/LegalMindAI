# Protocole Expérimental — Benchmark des Modèles d'Embedding (Phase 5)

**Projet :** LegalMind AI — EMSI Marrakech  
**Périmètre strict :** Sous-corpus éligible `data/processed/subsets/retrieval_eligible.parquet` (**1 944 articles** : `1 316` `obligations_contracts`, `628` `labor_law`). Les `206` articles OCR de `CON_LAW_31_08` restent strictement exclus de l'index fiable.

---

## 1. Objectif du protocole

Comparer objectivement trois modèles d'embeddings multilingues (`intfloat/multilingual-e5-small`, `intfloat/multilingual-e5-base`, `BAAI/bge-m3`) sur des conditions **identiques, traçables et reproductibles**, afin de sélectionner le meilleur compromis entre qualité de retrieval juridique marocain, latence et contraintes matérielles (Windows 7,37 Go RAM / GTX 1650 Ti 4 Go VRAM / Google Colab gratuit).

---

## 2. Construction du jeu d'évaluation (Dev vs Test)

Pour éviter toute fuite de données et tout sur-ajustement (*overfitting*) des paramètres de chunking ou de recherche :

1. **Séparation stricte en deux jeux disjoints :**
   - **Jeu de développement (`data/evaluation/retrieval_dev.jsonl`) :** ~30–40 questions juridiques annotées, utilisées pour calibrer le format d'en-tête de métadonnées, le chevauchement (*overlap*) des articles longs et les seuils.
   - **Jeu de test final (`data/evaluation/retrieval_test.jsonl`) :** ~30–40 questions juridiques **gelées**, jamais utilisées pendant l'optimisation, servant uniquement à la mesure finale comparative.
2. **Couverture des profils de questions :**
   - Questions factuelles directes sur un article (ex. délai de préavis, période d'essai, vice caché).
   - Questions avec **négations juridiques** (`ne peut`, `sans motif`, `interdiction`).
   - Questions **multi-articles / synthétiques** nécessitant 2 à 3 articles pertinents.
   - Questions **hors-corpus / négatives** (ex. protection du consommateur ou droit pénal) pour mesurer la capacité à ne pas remonter de faux positifs confiants.
3. **Traçabilité des annotations :** Chaque question comporte `question_id`, `split` (`dev` ou `test`), `legal_domain`, `query_text`, `relevant_article_ids` (vérifiés manuellement dans `retrieval_eligible.parquet`), et `difficulty`.

---

## 3. Conditions expérimentales contrôlées

- **Modèle unique par index :** Les documents et les requêtes d'un même essai utilisent **impérativement le même modèle**, le même tokenizer, la même méthode de pooling, la même normalisation L2 et les préfixes exacts requis (`query: ` / `passage: ` pour E5 ; aucun préfixe pour BGE-M3).
- **Aucune troncature silencieuse :** Lors de la Phase 5B, la longueur réelle en tokens (préfixe + en-tête de métadonnées + texte de l'article + tokens spéciaux) est mesurée avec le tokenizer exact de chaque modèle avant encodage. Tout article dépassant le budget sûr est découpé selon la stratégie *parent-child* documentée.
- **Moteur d'indexation commun :** `FAISS IndexFlatIP` sur vecteurs `float32` normalisés L2 (équivalent exact à la similarité cosinus sur `~1 966` vecteurs, sans perte d'approximation).

---

## 4. Métriques d'évaluation

### 4.1 Métriques de qualité de retrieval
- **Recall@1, Recall@3, Recall@5, Recall@10** : proportion d'articles pertinents retrouvés dans le top-$K$ (après agrégation au niveau `article_id` via le score maximal de ses chunks *child* si un article a été découpé).
- **Precision@K** ($K \in \{1, 3, 5\}$) : pertinence moyenne des $K$ premiers articles retournés.
- **MRR (Mean Reciprocal Rank)** : réactivité pour placer le premier article pertinent en tête.
- **nDCG@K** ($K \in \{5, 10\}$) : qualité du classement complet en tenant compte de la position.

### 4.2 Métriques systèmes et coûts
- **Temps total d'encodage du corpus** (secondes, CPU/GPU précisé).
- **Latence moyenne de recherche par requête** (millisecondes, sur CPU local Windows pour simuler l'inférence en production).
- **Taille de l'index FAISS et des vecteurs** (Mo sur disque et RAM).
- **Pic de consommation RAM / VRAM** observé.

---

## 5. Critères de décision

Le choix final du modèle pour la Phase 5B/6 reposera sur :
1. La performance sur le **jeu de test gelé** (`Recall@5`, `MRR`, `nDCG@10`).
2. La capacité à respecter l'intégralité des articles longs sans perte d'information.
3. L'exécutabilité fluide de l'encodage des **requêtes utilisateur en local** sur le poste Windows (7,37 Go RAM / CPU ou GTX 1650 Ti) en un temps compatible avec une API FastAPI interactive.
