# Architecture technique — LegalMind AI

Ce document décrit l'architecture logicielle et de données cible de **LegalMind AI**.

## 1. Principes directeurs

- **Modularité :** séparation stricte entre collecte (`ingestion`), normalisation (`preprocessing`), recherche (`retrieval`), génération (`generation`) et évaluation (`evaluation`).
- **Reproductibilité :** configuration centralisée dans `configs/project.yaml`, graine aléatoire fixée (`seed: 42`), séparation des données brutes (`data/raw/`) et transformées (`data/interim/`, `data/processed/`).
- **Sobriété matérielle :** exécution locale compatible avec 8 Go de RAM sous Windows ; déport des calculs intensifs (embeddings volumineux, fine-tuning LoRA/QLoRA) sur Google Colab.
- **Traçabilité juridique :** chaque segment de texte (*chunk*) conserve les métadonnées de sa source officielle, sa date de consultation, la référence du texte et le numéro d'article.

## 2. Organisation du dépôt

```text
iagentextprojet/
├── artifacts/
│   ├── indexes/        # Index vectoriels et BM25 (ignorés par Git)
│   └── models/         # Adaptateurs LoRA / modèles locaux (ignorés par Git)
├── backend/            # API FastAPI (Phase 11)
├── configs/            # Fichiers de configuration YAML
├── data/
│   ├── raw/            # Documents bruts officiels (ignorés par Git)
│   ├── interim/        # Textes extraits et nettoyés (ignorés par Git)
│   ├── processed/      # Chunks structurés prêts pour l'indexation (ignorés par Git)
│   └── evaluation/     # Jeux de test Q/A annotés
├── docs/               # Documentation technique et stratégie de données
├── frontend/           # Application React (Phase 12)
├── notebooks/          # Notebooks d'exploration et d'entraînement Colab
├── reports/            # Rapports de phase et résultats d'évaluation
├── scripts/            # Scripts CLI séquentiels (00_*, 01_*, ...)
├── src/                # Code source Python modulaire
│   ├── ingestion/
│   ├── preprocessing/
│   ├── retrieval/
│   ├── generation/
│   └── evaluation/
└── tests/              # Suite de tests unitaires et d'intégration pytest
```

## 3. Flux de données cible (Pipeline RAG)

```text
[Sources officielles marocaines]
        │
        ▼ (src/ingestion)
[data/raw/ + métadonnées de traçabilité]
        │
        ▼ (src/preprocessing)
[data/processed/ : chunks par article + hiérarchie]
        │
        ▼ (src/retrieval)
[Index BM25 + Index Vectoriel] ──► [Recherche Hybride + Reranking]
                                            │
                                            ▼ (src/generation)
                                   [LLM + Prompt avec citations]
                                            │
                                            ▼ (src/evaluation)
                                   [Réponse sourcée + Métriques]
```

## 4. Architecture applicative future

- **Backend (`backend/`) :** FastAPI exposant des endpoints typés via Pydantic pour l'interrogation juridique, l'analyse de documents et la consultation des sources citées.
- **Frontend (`frontend/`) :** Interface React affichant la réponse générée, les articles cités avec un panneau de vérification des extraits sources, et un avertissement permanent rappelant le rôle purement informatif de l'outil.
