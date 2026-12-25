"""Interface en ligne de commande pour la recherche sémantique juridique (Phase 5E).

Exemples :
    .\.venv\Scripts\python.exe scripts/21_search_legal_corpus.py --query "Quel est le délai de préavis ?" --model multilingual-e5-small --top-k 5
    .\.venv\Scripts\python.exe scripts/21_search_legal_corpus.py --interactive --model multilingual-e5-small
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.retrieval.retrieval_service import LegalRetrievalService


def _print_text_response(resp: dict) -> None:
    t = resp["timings"]
    print("=" * 72)
    print(f"Question : {resp['query']}")
    print(f"Modèle   : {resp['model_id']} (révision {resp['model_revision'][:8]}) | Mode : {resp['mode']}")
    print(
        f"Temps    : chargement={t['model_load_s']}s (réutilisé={t['reused_loaded_model']}) | "
        f"encodage={t['query_encode_ms']} ms | FAISS={t['faiss_search_ms']} ms | total={t['total_search_ms']} ms"
    )
    if resp.get("scope_warning"):
        print(f"[AVERTISSEMENT PÉRIMÈTRE] {resp['scope_warning']}")
    if not resp["results"]:
        print("Aucun résultat retourné dans le périmètre couvert.")
        return
    for r in resp["results"]:
        excerpt = r["chunk_text"].replace("\n", " ")[:180]
        print(
            f"\n[{r['rank']}] score={r['similarity_score']:.4f} | {r['parent_article_id']} "
            f"(Art. {r['article_number']}, {r['document_id']}, p.{r['page_start']}-{r['page_end']})"
        )
        print(f"    Source : {r['document_title']} | Domaine : {r['legal_domain']} | Statut : {r['legal_currency_status']}")
        print(f"    Extrait: {excerpt}...")


def main() -> int:
    parser = argparse.ArgumentParser(description="Recherche sémantique dans le corpus juridique marocain.")
    parser.add_argument("--query", type=str, default=None, help="Question juridique en français.")
    parser.add_argument("--model", type=str, default="multilingual-e5-small", help="Modèle d'embedding.")
    parser.add_argument("--top-k", type=int, default=5, help="Nombre de résultats à retourner.")
    parser.add_argument("--domain", type=str, default=None, help="Filtre domaine (labor_law, obligations_contracts).")
    parser.add_argument("--mode", type=str, default="articles", choices=["articles", "chunks"])
    parser.add_argument("--output-format", type=str, default="text", choices=["text", "json"])
    parser.add_argument("--interactive", action="store_true", help="Mode interactif sans recharger le modèle.")
    args = parser.parse_args()

    if not args.interactive and not args.query:
        parser.error("Fournir --query ou --interactive.")

    service = LegalRetrievalService(model_name=args.model, project_root=PROJECT_ROOT)
    try:
        if args.interactive:
            print("Mode interactif LegalMind AI (tapez 'exit' ou 'quit' pour quitter).")
            while True:
                q = input("\nQuestion > ").strip()
                if q.lower() in {"exit", "quit", "q"}:
                    break
                if not q:
                    continue
                resp = service.search(q, top_k=args.top_k, domain=args.domain, mode=args.mode)
                if args.output_format == "json":
                    print(json.dumps(resp, ensure_ascii=False, indent=2))
                else:
                    _print_text_response(resp)
        else:
            resp = service.search(args.query, top_k=args.top_k, domain=args.domain, mode=args.mode)
            if args.output_format == "json":
                print(json.dumps(resp, ensure_ascii=False, indent=2))
            else:
                _print_text_response(resp)
    finally:
        service.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
