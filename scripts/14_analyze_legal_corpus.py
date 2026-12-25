"""Script principal de la Phase 4 : Analyse exploratoire du corpus juridique (EDA).

Vérifie l'intégrité des datasets de la Phase 3D, calcule les statistiques
descriptives, textuelles, lexicales, qualité et de chunking, génère les
visualisations et exporte les résultats dans ``reports/eda/``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.chunking_analysis import (
    analyze_chunking_budgets,
    estimate_tokens_heuristic,
)
from src.analysis.corpus_statistics import (
    build_length_statistics_table,
    compute_article_text_metrics,
    compute_descriptive_summary,
    compute_domain_and_document_tables,
    compute_metadata_completeness,
    identify_atypical_articles,
)
from src.analysis.lexical_analysis import run_lexical_analysis
from src.analysis.quality_analysis import analyze_duplicates_and_quality
from src.analysis.visualizations import generate_all_figures


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_processed_integrity(manifest_path: Path, project_root: Path | None = None) -> dict[str, Any]:
    """Vérifie les empreintes SHA-256 des fichiers ``data/processed/`` listés dans ``output_sha256``."""
    root = project_root or PROJECT_ROOT
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_hashes = manifest.get("output_sha256")
    if not isinstance(output_hashes, dict) or not output_hashes:
        raise ValueError(
            f"Le manifeste {manifest_path} ne contient aucune empreinte valide dans 'output_sha256'."
        )

    results: dict[str, Any] = {}
    for rel_path, expected_sha in output_hashes.items():
        if not rel_path or not expected_sha:
            raise ValueError(f"Entrée d'empreinte invalide dans 'output_sha256' : {rel_path!r}")
        abs_path = root / rel_path
        if not abs_path.exists():
            raise FileNotFoundError(f"Fichier manquant dans data/processed/ : {abs_path}")
        actual_sha = _sha256_file(abs_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Incohérence SHA-256 pour {rel_path} : attendu {expected_sha}, obtenu {actual_sha}"
            )
        results[rel_path] = {
            "path": rel_path,
            "sha256": actual_sha,
            "verified": True,
        }
    return {
        "dataset_version": manifest.get("dataset_version"),
        "dataset_schema_version": manifest.get("dataset_schema_version"),
        "segmentation_pipeline_version": manifest.get("segmentation_pipeline_version"),
        "verified_files": results,
    }


def _load_supplementary_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main() -> int:
    config_path = PROJECT_ROOT / "configs" / "eda.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    eda_cfg = cfg["eda"]

    manifest_path = PROJECT_ROOT / "data" / "processed" / "metadata" / "dataset_manifest.json"
    articles_parquet = PROJECT_ROOT / "data" / "processed" / "legal_articles.parquet"
    supplementary_jsonl = PROJECT_ROOT / "data" / "processed" / "legal_supplementary_text.jsonl"
    eda_output_dir = PROJECT_ROOT / "reports" / "eda"
    figures_dir = PROJECT_ROOT / "reports" / "figures" / "phase04"

    eda_output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("[Phase 4 EDA] Vérification de l'intégrité des datasets...")
    integrity_info = _verify_processed_integrity(manifest_path)

    df = pd.read_parquet(articles_parquet)
    supplementary_count = _load_supplementary_count(supplementary_jsonl)
    print(f"[Phase 4 EDA] Articles chargés : {len(df)} | Passages supplémentaires : {supplementary_count}")

    # 1. Statistiques descriptives et textuelles
    df_enriched = compute_article_text_metrics(df)
    descriptive_summary = compute_descriptive_summary(df_enriched, supplementary_count=supplementary_count)
    length_stats_df = build_length_statistics_table(df_enriched)
    domain_df, document_df = compute_domain_and_document_tables(df_enriched)
    completeness_df = compute_metadata_completeness(df_enriched)

    thresholds = eda_cfg["length_thresholds"]
    atypical = identify_atypical_articles(
        df_enriched,
        very_short_chars=int(thresholds["very_short_chars"]),
        very_long_chars=int(thresholds["very_long_chars"]),
    )

    # 2. Analyse lexicale
    stopwords = set(eda_cfg["french_stopwords_for_lexical_eda"])
    lexical_stats = run_lexical_analysis(
        df_enriched,
        stopwords=stopwords,
        top_n=int(eda_cfg["top_n_terms"]),
    )

    # 3. Qualité, doublons et anomalies
    near_cfg = eda_cfg["near_duplicates"]
    quality_res = analyze_duplicates_and_quality(
        df_enriched,
        shingle_size=int(near_cfg["shingle_size"]),
        jaccard_threshold=float(near_cfg["jaccard_threshold"]),
        min_words_for_shingles=int(near_cfg["min_words_for_shingles"]),
        very_short_chars=int(thresholds["very_short_chars"]),
    )

    # 4. Analyse de chunking (heuristique)
    chunk_cfg = eda_cfg["token_estimation"]
    df_tokens = estimate_tokens_heuristic(
        df_enriched,
        words_to_tokens_factor=float(chunk_cfg["words_to_tokens_factor"]),
        chars_to_tokens_divisor=float(chunk_cfg["chars_to_tokens_divisor"]),
    )
    budgets = [int(b) for b in chunk_cfg["budgets"]]
    chunk_full = analyze_chunking_budgets(df_tokens, budgets, scope_label="full_corpus")
    chunk_elig = analyze_chunking_budgets(
        df_tokens[df_tokens["eligible_for_reliable_retrieval"] == True],
        budgets,
        scope_label="eligible_corpus",
    )
    chunk_excl = analyze_chunking_budgets(
        df_tokens[df_tokens["eligible_for_reliable_retrieval"] == False],
        budgets,
        scope_label="excluded_corpus",
    )
    chunking_df = pd.concat([chunk_full, chunk_elig, chunk_excl], ignore_index=True)

    # 5. Génération des visualisations
    dpi = int(eda_cfg["figure_dpi"])
    figure_paths = generate_all_figures(
        df_enriched=df_enriched,
        domain_df=domain_df,
        document_df=document_df,
        completeness_df=completeness_df,
        lexical_stats=lexical_stats,
        chunking_df=chunking_df,
        output_dir=figures_dir,
        dpi=dpi,
    )
    print(f"[Phase 4 EDA] {len(figure_paths)} figures générées dans {figures_dir}")

    # 6. Export des artefacts EDA
    corpus_stats_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_integrity": integrity_info,
        "descriptive_summary": descriptive_summary,
        "atypical_articles": atypical,
        "quality_summary": {
            "exact_duplicate_groups": len(quality_res["exact_duplicates"]),
            "normalized_duplicate_groups": len(quality_res["normalized_duplicates"]),
            "same_number_same_doc_count": len(quality_res["same_number_same_doc"]),
            "near_duplicate_pairs_count": len(quality_res["near_duplicates"]),
            "anomalies_count": len(quality_res["anomalies"]),
            "near_duplicates": quality_res["near_duplicates"],
            "exact_duplicates": quality_res["exact_duplicates"],
            "normalized_duplicates": quality_res["normalized_duplicates"],
        },
    }
    corpus_stats_path = eda_output_dir / "corpus_statistics.json"
    corpus_stats_path.write_text(json.dumps(corpus_stats_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    domain_csv_path = eda_output_dir / "domain_statistics.csv"
    domain_df.to_csv(domain_csv_path, index=False, encoding="utf-8")

    document_csv_path = eda_output_dir / "document_statistics.csv"
    document_df.to_csv(document_csv_path, index=False, encoding="utf-8")

    length_csv_path = eda_output_dir / "article_length_statistics.csv"
    length_stats_df.to_csv(length_csv_path, index=False, encoding="utf-8")

    lexical_json_path = eda_output_dir / "lexical_statistics.json"
    lexical_json_path.write_text(json.dumps(lexical_stats, ensure_ascii=False, indent=2), encoding="utf-8")

    completeness_csv_path = eda_output_dir / "metadata_completeness.csv"
    completeness_df.to_csv(completeness_csv_path, index=False, encoding="utf-8")

    anomalies_jsonl_path = eda_output_dir / "detected_anomalies.jsonl"
    with anomalies_jsonl_path.open("w", encoding="utf-8") as f:
        for item in quality_res["anomalies"]:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    chunking_csv_path = eda_output_dir / "chunking_budget_analysis.csv"
    chunking_df.to_csv(chunking_csv_path, index=False, encoding="utf-8")

    # Manifeste EDA
    output_files = [
        corpus_stats_path,
        domain_csv_path,
        document_csv_path,
        length_csv_path,
        lexical_json_path,
        completeness_csv_path,
        anomalies_jsonl_path,
        chunking_csv_path,
    ]
    manifest_payload = {
        "eda_pipeline_version": cfg["eda"]["version"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version": integrity_info.get("dataset_version"),
        "dataset_schema_version": integrity_info.get("dataset_schema_version"),
        "outputs": {
            p.name: {
                "path": str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": p.stat().st_size,
                "sha256": _sha256_file(p),
            }
            for p in output_files
        },
        "figures": [
            {
                "name": Path(fp).name,
                "path": str(Path(fp).relative_to(PROJECT_ROOT)).replace("\\", "/"),
                "size_bytes": Path(fp).stat().st_size,
                "sha256": _sha256_file(Path(fp)),
            }
            for fp in figure_paths
        ],
    }
    eda_manifest_path = eda_output_dir / "eda_manifest.json"
    eda_manifest_path.write_text(json.dumps(manifest_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[Phase 4 EDA] Analyse terminée. Manifeste : {eda_manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
