# Contrat d’interface du Retriever

Ce contrat est préparatoire à l’intégration RAG. Aucun LLM ni pipeline de génération n’est implémenté ici.

## Entrée

- `query`: question en français.
- `top_k`: nombre d’articles parents distincts à retourner; valeur initiale 5.
- Retriever sélectionné sur dev: BGE-M3, révision `5617a9f61b028005a4858fdac845db406aefb181`, dimension 1024, vecteurs normalisés L2, `IndexFlatIP`.
- Chaque modèle doit appliquer son préfixe de requête documenté par son pipeline d’encodage.

## Sortie par article parent

```json
{
  "article_id": "LAB_LAW_65_99_ART_0014",
  "article_number": "14",
  "document_title": "…",
  "passages": [
    {
      "chunk_id": "…",
      "text": "Texte juridique canonique du passage…",
      "similarity_score": 0.0,
      "source_pages": [1],
      "source_url": "…",
      "publication_or_consolidation_date": null
    }
  ]
}
```

Les chunks sont classés puis dédupliqués selon `parent_article_id`. Si plusieurs chunks du même article sont récupérés, l’article n’apparaît qu’une fois et les passages retenus sont conservés dans `passages`. `similarity_score` est le score dense cosinus équivalent (produit scalaire après normalisation L2); il ne représente pas une probabilité.

Les citations produites en aval doivent utiliser `article_number` de la métadonnée structurée, jamais un numéro deviné depuis le texte du chunk (des appels de notes ou des artefacts de mise en page peuvent y être accolés). Les pages et URL doivent venir des métadonnées de provenance; une valeur absente reste `null` et ne doit pas être inventée.

## Périmètre et limites

Le corpus candidat comprend 1 944 articles natifs et 1 999 chunks. Les 206 articles OCR non validés sont exclus. Le droit de la consommation ne fait donc pas partie du périmètre de retrieval fiable actuel. Les dates de consolidation/publication et l’actualité juridique ne sont pas garanties par le seul fait qu’un passage est indexé; une vérification de source officielle reste nécessaire.

Le choix BGE-M3 est `selected_on_exploratory_dev`. Il n’est pas évalué sur test et les annotations candidates n’ont pas encore reçu de validation humaine.
