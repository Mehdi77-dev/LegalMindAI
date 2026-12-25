"""Script de validation qualité du catalogue configs/legal_sources.yaml (Phase 2A).

Fonctionne entièrement hors ligne (aucun appel réseau).
Vérifie le schéma, l'unicité des identifiants, la validité syntaxique des URLs,
la couverture des domaines juridiques et la cohérence des statuts.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROJECT_CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"
CATALOG_PATH = PROJECT_ROOT / "configs" / "legal_sources.yaml"

REQUIRED_FIELDS = [
    "document_id",
    "title",
    "legal_domain",
    "corpus_scope",
    "legal_reference",
    "document_type",
    "language",
    "country",
    "issuing_authority",
    "promulgation_date",
    "publication_date",
    "consolidation_date",
    "official_bulletin_reference",
    "source_page_url",
    "download_url",
    "expected_format",
    "access_status",
    "version_status",
    "reuse_status",
    "verification_date",
    "verification_notes",
    "related_document_ids",
    "approval_status",
]


def is_valid_http_url(url: str) -> bool:
    """Vérifie qu'une chaîne est une URL HTTP/HTTPS syntaxiquement valide."""
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def load_yaml(path: Path) -> dict[str, Any]:
    """Charge un fichier YAML encodé en UTF-8."""
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError(f"Structure YAML invalide dans {path}")
    return data


def validate_catalog(catalog: dict[str, Any], project_config: dict[str, Any]) -> list[str]:
    """Valide le catalogue et retourne la liste des erreurs détectées."""
    errors: list[str] = []

    documents = catalog.get("documents")
    if not isinstance(documents, list) or not documents:
        return ["La clé 'documents' est absente ou vide."]

    status_defs = catalog.get("status_definitions", {})
    allowed_scopes = set(status_defs.get("corpus_scope", []))
    allowed_types = set(status_defs.get("document_type", []))
    allowed_access = set(status_defs.get("access_status", []))
    allowed_version = set(status_defs.get("version_status", []))
    allowed_reuse = set(status_defs.get("reuse_status", []))
    allowed_approval = set(status_defs.get("approval_status", []))

    expected_domains = {
        item["id"] for item in project_config.get("legal_domains", {}).get("initial", [])
    }

    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    seen_download_urls: set[str] = set()
    domain_counts: Counter[str] = Counter()

    for idx, doc in enumerate(documents):
        if not isinstance(doc, dict):
            errors.append(f"Document #{idx} n'est pas un dictionnaire.")
            continue

        doc_id = doc.get("document_id", f"<index_{idx}>")

        # 1. Champs obligatoires
        for field in REQUIRED_FIELDS:
            if field not in doc:
                errors.append(f"[{doc_id}] Champ obligatoire manquant : '{field}'.")

        # 2. Unicité document_id
        if isinstance(doc_id, str):
            if doc_id in seen_ids:
                errors.append(f"[{doc_id}] Identifiant dupliqué.")
            seen_ids.add(doc_id)

        # 3. Unicité du titre normalisé
        title = doc.get("title")
        if isinstance(title, str):
            norm_title = " ".join(title.lower().split())
            if norm_title in seen_titles:
                errors.append(f"[{doc_id}] Titre manifestement dupliqué : {title}")
            seen_titles.add(norm_title)

        # 4. Domaine juridique
        domain = doc.get("legal_domain")
        if domain not in expected_domains:
            errors.append(f"[{doc_id}] Domaine juridique inconnu : '{domain}'.")
        else:
            domain_counts[domain] += 1

        # 5. Validité des URLs
        page_url = doc.get("source_page_url")
        if page_url is not None and (not isinstance(page_url, str) or not is_valid_http_url(page_url)):
            errors.append(f"[{doc_id}] source_page_url invalide : {page_url}")

        dl_url = doc.get("download_url")
        if dl_url is not None:
            if not isinstance(dl_url, str) or not is_valid_http_url(dl_url):
                errors.append(f"[{doc_id}] download_url invalide : {dl_url}")
            elif dl_url in seen_download_urls:
                errors.append(f"[{doc_id}] download_url dupliquée : {dl_url}")
            else:
                seen_download_urls.add(dl_url)

        # 6. Cohérence des statuts et périmètre linguistique
        corpus_scope = doc.get("corpus_scope")
        if corpus_scope not in allowed_scopes:
            errors.append(f"[{doc_id}] corpus_scope invalide : {corpus_scope}")
        if doc.get("document_type") not in allowed_types:
            errors.append(f"[{doc_id}] document_type invalide : {doc.get('document_type')}")
        if doc.get("access_status") not in allowed_access:
            errors.append(f"[{doc_id}] access_status invalide : {doc.get('access_status')}")
        if doc.get("version_status") not in allowed_version:
            errors.append(f"[{doc_id}] version_status invalide : {doc.get('version_status')}")
        if doc.get("reuse_status") not in allowed_reuse:
            errors.append(f"[{doc_id}] reuse_status invalide : {doc.get('reuse_status')}")
        if doc.get("approval_status") not in allowed_approval:
            errors.append(f"[{doc_id}] approval_status invalide : {doc.get('approval_status')}")

        if doc.get("access_status") == "verified_pdf" and not dl_url:
            errors.append(f"[{doc_id}] access_status='verified_pdf' exige une download_url non nulle.")

        if corpus_scope == "initial_fr_corpus" and doc.get("language") != "fr":
            errors.append(f"[{doc_id}] Langue attendue 'fr' pour initial_fr_corpus, trouvé : {doc.get('language')}")
        elif corpus_scope == "external_reference_only" and doc.get("language") not in {"fr", "ar"}:
            errors.append(f"[{doc_id}] Langue non supportée pour external_reference_only : {doc.get('language')}")

    # 7. Couverture des trois domaines
    for domain in expected_domains:
        if domain_counts[domain] == 0:
            errors.append(f"Domaine initial non couvert : '{domain}'.")

    # 8. Cohérence des liens related_document_ids
    for doc in documents:
        doc_id = doc.get("document_id")
        related = doc.get("related_document_ids", [])
        if not isinstance(related, list):
            errors.append(f"[{doc_id}] related_document_ids doit être une liste.")
            continue
        for rel_id in related:
            if rel_id not in seen_ids:
                errors.append(f"[{doc_id}] related_document_id inconnu : '{rel_id}'.")

    return errors


def main() -> int:
    """Point d'entrée CLI pour la validation du catalogue."""
    print("=== Validation du catalogue des sources juridiques (Phase 2A) ===")
    if not CATALOG_PATH.is_file():
        print(f"[ERREUR] Catalogue introuvable : {CATALOG_PATH}")
        return 1
    if not PROJECT_CONFIG_PATH.is_file():
        print(f"[ERREUR] Configuration projet introuvable : {PROJECT_CONFIG_PATH}")
        return 1

    catalog = load_yaml(CATALOG_PATH)
    project_config = load_yaml(PROJECT_CONFIG_PATH)
    errors = validate_catalog(catalog, project_config)

    if errors:
        print(f"[ÉCHEC] {len(errors)} erreur(s) détectée(s) :")
        for err in errors:
            print(f"  - {err}")
        return 1

    docs = catalog["documents"]
    by_domain = Counter(d["legal_domain"] for d in docs)
    by_access = Counter(d["access_status"] for d in docs)
    print(f"[OK] Catalogue valide : {len(docs)} documents catalogués.")
    print(f"[OK] Répartition par domaine : {dict(by_domain)}")
    print(f"[OK] Répartition par access_status : {dict(by_access)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
