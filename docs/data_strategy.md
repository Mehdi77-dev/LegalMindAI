# Stratégie de données — LegalMind AI

Ce document définit les règles de gouvernance, de collecte et de structuration du corpus juridique marocain pour **LegalMind AI**.

## 1. Domaines juridiques initiaux

Conformément à `configs/project.yaml`, le corpus initial (en langue française) couvre trois domaines prioritaires à fort impact pratique :
1. **Droit du travail** (ex. Code du travail — Loi n° 65-99).
2. **Obligations et contrats** (ex. Dahir des Obligations et des Contrats — DOC).
3. **Protection du consommateur** (ex. Loi n° 31-08 édictant des mesures de protection du consommateur).

## 2. Primauté des sources officielles marocaines

Afin de garantir la fiabilité juridique et de limiter les hallucinations à la source, la collecte privilégie exclusivement les **sources institutionnelles et officielles marocaines**, notamment :
- **Secrétariat Général du Gouvernement (SGG)** — Bulletin Officiel du Royaume du Maroc.
- **Portail national des textes juridiques / Ministère de la Justice** (ex. *Adala*).
- Textes consolidés officiels publiés par les institutions publiques compétentes.

Les blogs non officiels, forums ou résumés tiers sans valeur normative sont exclus du corpus principal.

## 3. Traçabilité et métadonnées obligatoires

Chaque document collecté dans `data/raw/` doit être accompagné d'une fiche de métadonnées structurée comprenant au minimum :
- `document_id` : identifiant unique et déterministe.
- `title` : intitulé officiel complet du texte législatif ou réglementaire.
- `domain` : domaine juridique (`labor_law`, `obligations_contracts`, `consumer_protection`).
- `source_institution` : organisme éditeur officiel (ex. SGG, Ministère de la Justice).
- `source_url` : URL exacte d'origine.
- `retrieval_date` : date de consultation / téléchargement (format ISO `YYYY-MM-DD`).
- `text_version` : référence de version, date de promulgation ou de dernière consolidation connue (Dahir / Loi / Bulletin Officiel).
- `language` : langue du document (`fr`).
- `checksum_sha256` : empreinte pour vérifier l'intégrité du fichier brut.

## 4. Granularité et références des articles

Lors du prétraitement (Phase 3), chaque segment extrait doit préserver :
- La hiérarchie normative : *Code / Loi → Livre → Titre → Chapitre → Section → Article*.
- Le numéro exact de l'article (ex. `Article 15`, `Article 230`).
- Le lien vers le `document_id` parent pour permettre une citation vérifiable dans les réponses du RAG.

## 5. Conditions de réutilisation et éthique

- **Vérification des conditions d'utilisation :** avant toute ingestion automatisée, vérifier les mentions légales, `robots.txt` et conditions de réutilisation des portails publics concernés.
- **Respect des serveurs :** limiter la cadence des requêtes (*rate limiting*) lors des collectes.
- **Données personnelles :** le corpus initial se compose uniquement de textes législatifs et réglementaires publics (aucune donnée personnelle ou décision non anonymisée ne doit être ingérée sans anonymisation préalable).
- **Aucune donnée synthétique de substitution :** aucun faux texte de loi ne sera généré pour combler un manque du corpus.
