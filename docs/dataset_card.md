# Dataset Card — LegalMind AI (Corpus Juridique Marocain v1.0.0)

**Version du dataset :** `1.0.0`  
**Version du schéma :** `1.0.0` (`data/processed/metadata/dataset_schema.json`)  
**Contexte académique :** Projet de 5ème année d'ingénierie IA & Data — EMSI Marrakech (Module IA générative textuelle).  

---

## 1. Description et objectifs

Ce dataset rassemble **2 150 articles juridiques marocains en langue française**, structurés et traçables jusqu'à leurs documents PDF officiels sources (`SHA-256` et pages exactes). Il est destiné à alimenter l'analyse exploratoire (EDA) et le futur pipeline RAG (*Retrieval-Augmented Generation*) de **LegalMind AI** (assistant d'information juridique, ne se substituant pas à un avocat).

---

## 2. Sources officielles et domaines juridiques

- **Droit du travail (`labor_law` — 628 articles) :**
  - `LAB_LAW_65_99` : Loi n° 65-99 relative au Code du travail (Adala, **589** articles, consolidé au `2011-10-26`).
  - 8 décrets d'application (`LAB_DEC_2_04_422`, `469`, `512`, `513`, `514`, `569`, `570`, `2_10_183`, `emploi.gov.ma`, **39** articles).
- **Obligations et contrats (`obligations_contracts` — 1 316 articles) :**
  - `OBL_DOC_1913` : Dahir formant Code des Obligations et des Contrats (Adala, **1 316** articles, consolidé au `2021-03-18`).
- **Protection du consommateur (`consumer_protection` — 206 articles) :**
  - `CON_LAW_31_08` : Loi n° 31-08 édictant des mesures de protection du consommateur (DGSSI, **206** articles, B.O. n° 5932 du `2011-04-07`, issu d'OCR).

*(La référence externe arabe `CON_LAW_31_08_AR_REF` consolidée au `2025-05-22` sur SGG est strictement exclue du dataset français.)*

---

## 3. Méthodologie de constitution

1. **Collecte contrôlée (Phase 2B) :** Téléchargement séquentiel avec vérification `SHA-256` et manifestes bruts.
2. **Extraction textuelle directe (Phase 3A) :** `PyMuPDF` page par page sur les 10 PDFs natifs (`535` pages).
3. **OCR (Phase 3B) :** `Tesseract 5.3.4` (`200 DPI`, `PSM 3`, `fra`, `original_gray`) sur Google Colab CPU pour les `25` pages scannées de `CON_LAW_31_08.pdf`.
4. **Nettoyage non destructif & segmentation (Phase 3C / 3C bis / 3C ter) :** Normalisation NFC, ligatures, suppression des en-têtes répétitifs, reconstruction des articles multipages, séparation typographique des exposants de notes (`OBL_DOC_1913`) et application des corrections visuelles versionnées (`configs/segmentation_corrections.yaml`, `v1.2.1`) pour `CON_LAW_31_08_ART_0065` et `CON_LAW_31_08_ART_0079`.
5. **Standardisation (Phase 3D) :** Validation Pydantic (`LegalArticleRecord`) et export déterministe JSONL + Parquet (`pyarrow 26.0.1`).

---

## 4. Schéma et statistiques

- **Dataset principal (`data/processed/legal_articles.{jsonl,parquet}`) :** **2 150** articles.
- **Sous-corpus `retrieval_eligible.parquet` :** **1 944** articles (`labor_law`: 628, `obligations_contracts`: 1 316).
- **Sous-corpus `review_required.parquet` :** **206** articles (`CON_LAW_31_08`).
- **Passages supplémentaires (`legal_supplementary_text.jsonl`) :** **274** segments (préambules, Dahirs de promulgation, listes modificatives, intitulés), exclus du retrieval fiable.

---

## 5. Critères d'éligibilité au retrieval fiable

Un article n'est marqué `eligible_for_reliable_retrieval = true` que s'il provient d'une extraction PDF native (`verification_status = "native_text"`), sans collision non résolue.  
Les **206 articles de `CON_LAW_31_08`** restent à `eligible_for_reliable_retrieval = false` (`verification_status = "ocr_review_required"`), distinguant :
- **203 articles** avec `ocr_low_confidence_detected` + `no_human_validation` + `ocr_unverified_source`.
- **3 articles** (p. 25 : `204`, `205`, `206`) avec `no_human_validation` + `ocr_unverified_source` uniquement.

---

## 6. Limitations, actualité et réutilisation

- **Limitations OCR :** Le texte de `CON_LAW_31_08` contient des artefacts OCR résiduels et n'a pas fait l'objet d'une relecture humaine intégrale.
- **Actualité juridique :** Les dates de consolidation (`2011-10-26` pour le Code du travail, `2021-03-18` pour le DOC) et de publication (`2011-04-07` pour la loi 31-08) ne garantissent pas l'intégration des amendements postérieurs.
- **Conditions de réutilisation :** Aucune licence ouverte explicite vérifiée sur les portails officiels. Usage strictement académique (recherche et prototypage à l'EMSI Marrakech) ; **redistribution publique et usage commercial ou de conseil juridique déconseillés / non autorisés**.
