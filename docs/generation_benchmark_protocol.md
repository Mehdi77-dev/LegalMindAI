# Protocole du benchmark génératif

## Objet et séparation dev/test

Ce protocole prépare l’évaluation de réponses générées ancrées dans le corpus juridique marocain. Le split test de 36 questions reste inaccessible pour sélectionner le LLM, le prompt, les paramètres de génération, le nombre de passages ou les règles d’abstention. Les 72 annotations demeurent candidates/pending jusqu’à revue humaine effective. Aucune note automatique ne devient une validation juridique.

Un pilote de comparaison de modèles, s’il est lancé, est limité à dev et doit être étiqueté exploratoire. La sélection définitive des prompts et réglages utilise dev uniquement. Un protocole gelé et des annotations suffisamment revues sont requis avant l’ouverture du test.

## Conditions expérimentales appariées

Pour chaque question, employer le même LLM, la même révision, le même tokenizer et chat template, `temperature=0`, le même budget `max_new_tokens`, et un prompt versionné:

1. **LLM seul**: question et instructions, sans passages retrieval.
2. **RAG**: même LLM et question avec les passages BGE-M3 (top 5 articles parents au point de départ) et métadonnées.
3. **RAG + garde-fous**: même entrée RAG plus contrôle du domaine, de la suffisance, de la validité des citations et abstention.

N’enlever les garde-fous que dans la condition 2; ne pas changer simultanément le modèle. Enregistrer erreurs, réponses brutes, prompt/hash, révision du modèle, versions des bibliothèques, matériel, précision, tokens d’entrée/sortie, temps de génération, mémoire max si disponible.

## Mesures

- **Exactitude par rapport aux références**: critères par question établis avant génération; rapporter les désaccords et couvrir les questions multi-articles.
- **Fidélité au contexte**: assertions vérifiables appuyées par les passages fournis, assertions non soutenues et contradictions.
- **Citations**: précision des citations (valides / émises), rappel/couverture des références nécessaires, existence de l’article dans le contexte, correspondance numéro/article.
- **Hallucinations**: assertions juridiques non présentes dans les sources ou contraires à celles-ci, évaluées avec une grille explicite.
- **Hors périmètre**: taux d’abstention appropriée, réponses injustifiées, refus excessifs sur questions couvertes.
- **Coût technique**: latence médiane et P95, tokens générés, mémoire GPU/RAM de pointe lorsque instrumentable.

Présenter des résultats appariés par question et intervalles d’incertitude (bootstrap par question, descriptif compte tenu du faible effectif). Ventiler par domaine, question simple/multi-article et answerable/OOS. Les jugements retrieval incomplets limitent l’interprétation: un passage non annoté n’est pas nécessairement non pertinent.

## Revue humaine

Une grille humaine doit examiner un échantillon couvrant erreurs, réponses correctes, citations, cas OOS et désaccords. Deux évaluateurs indépendants et une résolution des divergences sont préférables. Les évaluateurs notent séparément exactitude, fidélité, exhaustivité, citation et abstention. Un LLM juge peut aider au tri, mais ses notes ne sont ni validation de juriste ni vérité terrain.

## Reproductibilité et critères de gel

Avant test, publier les hashes du dataset d’évaluation, des prompts, du modèle, de la configuration retriever et des scripts. Fixer les seuils et règles de refus sur dev. Conserver les sorties complètes et les traces de citations. Le split test ne sert qu’à une évaluation finale unique, sans retouche du modèle, prompts ou seuils en fonction de ses résultats.

## Limites

L’ensemble est petit (72 items, dont 12 OOS) et les labels sont actuellement pending. Les versions documentaires peuvent être anciennes; les 206 articles OCR sont exclus et la protection du consommateur est hors périmètre fiable. Une réponse bien formulée n’établit ni validité juridique ni actualité de la règle.

## Addendum Phase 7 — protocole final gelé avant test

La version Phase 7 est préenregistrée dans `configs/phase07_frozen_protocol.yaml`. Elle fixe Qwen2.5-3B-Instruct (commit `aa8e72537993ba99e69dfaafa59ed015b17504d1`), FP16 Colab, P0, entrée 2 048 tokens, 512 nouveaux tokens, décodage greedy et `phase06g6_publication_v2`. Le seuil cosinus reste désactivé. Les conditions sont LLM seul, RAG baseline et RAG gardé; les gardes peuvent bloquer avant un appel au générateur. Les réglages ne sont pas ajustés depuis le test.

Les références de retrieval sont le set de treize méthodes déjà implémentées et reproductibles en Phase 5 : BM25, E5 Small/Base, BGE-M3, plus RRF des trois denses pour `k=10,30,60`. Les classements RRF sont formés à partir des classements complets d'articles parents; le top 10 est exporté pour Recall/Precision/MRR/nDCG/HitRate à K fixé. Reranking, expansion de requête et filtrage de preuve ne sont pas ajoutés dans cette phase, faute de variante déjà configurée et préenregistrée.

Le bundle Colab ne contient ni labels, ni réponses attendues, ni jugements, ni articles attendus. L'import valide l'inventaire complet question×méthode et question×condition, les empreintes et le split exact. L'analyse test est une action distincte et explicite après import. Tant qu'aucune revue humaine n'est consignée, les scores sont des évaluations contre références candidates; les citations et autorisations structurelles n'établissent pas un soutien sémantique ni une validité juridique.
