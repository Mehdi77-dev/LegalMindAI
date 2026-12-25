"""Generate scientific figures and dev-only OOS score analysis from existing artifacts.

No model is loaded and no embedding is generated. Query vectors are read from the
already imported exploratory_dev_vectors.zip and scored against existing FAISS indexes.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "reports/retrieval/exploratory_dev_results"
FIGURES = ROOT / "reports/figures/phase05F2"
ZIP = ROOT / "artifacts/colab/exploratory_dev_vectors.zip"
INDEX_DIR = ROOT / "artifacts/versions/indexes_v1.1.0_candidate"
MODELS = {
    "multilingual_e5_small": ("M2_E5S", 384),
    "multilingual_e5_base": ("M3_E5B", 768),
    "bge_m3": ("M4_BGE", 1024),
}
LABELS = {
    "M1_BM25": "BM25",
    "M2_E5S": "E5 Small dense",
    "M3_E5B": "E5 Base dense",
    "M4_BGE": "BGE-M3 dense",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_bar(rows, metric, title, filename, ylabel="Score"):
    rows = sorted(rows, key=lambda r: float(r["mean"]), reverse=True)
    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
    ax.bar([LABELS.get(r["method"], r["method"].replace("_", " ")) for r in rows],
           [float(r["mean"]) for r in rows], color="#3568a8")
    ax.set_title(title); ax.set_ylabel(ylabel); ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelrotation=55); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIGURES / filename, dpi=300, facecolor="white"); plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    aggregate = read_csv(RESULTS / "aggregate_metrics.csv")
    perq = read_csv(RESULTS / "per_question.csv")
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    if summary.get("mode") != "exploratory_dev" or summary.get("test_questions_included") != 0 or summary.get("test_metrics_computed"):
        raise ValueError("Refus: les sorties ne respectent pas le protocole dev-only")
    if len(summary.get("methods", {})) != 13:
        raise ValueError("Les métriques des 13 configurations ne sont pas disponibles")

    metric_rows = [r for r in aggregate if r["metric"] in {"recall@5", "mrr", "ndcg@10"}]
    for metric, title, filename in [
        ("recall@5", "Recall@5 par configuration — dev", "recall_at_5.png"),
        ("mrr", "MRR par configuration — dev", "mrr.png"),
        ("ndcg@10", "nDCG@10 par configuration — dev", "ndcg_at_10.png"),
    ]:
        save_bar([r for r in metric_rows if r["metric"] == metric], metric, title, filename)

    recalls = {r["method"]: r for r in aggregate if r["metric"].startswith("recall@")}
    methods = list(summary["methods"])
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    for method in methods:
        vals = [float(next(r["mean"] for r in aggregate if r["method"] == method and r["metric"] == f"recall@{k}")) for k in (1, 3, 5, 10)]
        ax.plot((1, 3, 5, 10), vals, marker="o", linewidth=1.5, label=method.replace("_", " "))
    ax.set(title="Recall selon K — dev", xlabel="Nombre d’articles parents K", ylabel="Recall", ylim=(0, 1.03)); ax.grid(alpha=.25); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIGURES / "recall_at_k.png", dpi=300, facecolor="white"); plt.close(fig)

    # RRF k sensitivity: three dense model families, all actual measured points.
    fig, ax = plt.subplots(figsize=(9, 5), facecolor="white")
    for prefix, label in (("M5_RRF_E5S", "RRF + E5 Small"), ("M6_RRF_E5B", "RRF + E5 Base"), ("M7_RRF_BGE", "RRF + BGE-M3")):
        vals = [float(next(r["mean"] for r in aggregate if r["method"] == f"{prefix}_k{k}" and r["metric"] == "recall@5")) for k in (10, 30, 60)]
        ax.plot((10, 30, 60), vals, marker="o", label=label)
    ax.set(title="Sensibilité de Recall@5 au paramètre RRF k — dev", xlabel="k RRF", ylabel="Recall@5", ylim=(0, 1.03)); ax.grid(alpha=.25); ax.legend()
    fig.tight_layout(); fig.savefig(FIGURES / "rrf_k_sensitivity.png", dpi=300, facecolor="white"); plt.close(fig)

    # Domain chart from question-level metric rows, weighted over questions in each domain.
    domains = sorted({r["domain"] for r in perq if r["answerable"] == "True"})
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    selected = ("M1_BM25", "M2_E5S", "M3_E5B", "M4_BGE", "M5_RRF_E5S_k10", "M6_RRF_E5B_k10", "M7_RRF_BGE_k10")
    width = .11; x = np.arange(len(domains))
    for j, method in enumerate(selected):
        vals = []
        for domain in domains:
            subset = [float(r["value"]) for r in perq if r["answerable"] == "True" and r["domain"] == domain and r["method"] == method and r["metric"] == "recall@5"]
            vals.append(float(np.mean(subset)) if subset else np.nan)
        ax.bar(x + (j - 3) * width, vals, width, label=method.replace("_", " "))
    ax.set(title="Recall@5 par domaine juridique — dev", ylabel="Recall@5", xticks=x, xticklabels=[d.replace("_", " ") for d in domains], ylim=(0, 1.05)); ax.grid(axis="y", alpha=.25); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIGURES / "recall_at_5_by_domain.png", dpi=300, facecolor="white"); plt.close(fig)

    # Metric by single/multi-article intent, derived from the question-level file.
    types = sorted({r["question_type"] for r in perq if r["answerable"] == "True"})
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    for j, method in enumerate(selected):
        vals = []
        for qtype in types:
            subset = [float(r["value"]) for r in perq if r["answerable"] == "True" and r["question_type"] == qtype and r["method"] == method and r["metric"] == "recall@5"]
            vals.append(float(np.mean(subset)) if subset else np.nan)
        ax.plot(types, vals, marker="o", label=method.replace("_", " "))
    ax.set(title="Recall@5 par type de question — dev", ylabel="Recall@5", ylim=(0, 1.05)); ax.tick_params(axis="x", labelrotation=30); ax.grid(alpha=.25); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(FIGURES / "recall_at_5_by_question_type.png", dpi=300, facecolor="white"); plt.close(fig)

    lat = summary.get("latency_components_ms", {})
    latency_rows = []
    for method, values in lat.items():
        key = "hybrid_total_ms" if "hybrid_total_ms" in values else "search_ms"
        if key in values:
            latency_rows.append({"method": method, "mean": values[key]["mean"], "median": values[key]["median"], "p95": values[key]["p95"], "metric": key})
    if latency_rows:
        fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
        latency_rows.sort(key=lambda r: r["mean"])
        ax.barh([r["method"].replace("_", " ") for r in latency_rows], [r["mean"] for r in latency_rows], color="#438a72")
        ax.set(title="Latence moyenne de recherche mesurée sur dev", xlabel="Millisecondes par requête"); ax.grid(axis="x", alpha=.25)
        fig.tight_layout(); fig.savefig(FIGURES / "latency_mean.png", dpi=300, facecolor="white"); plt.close(fig)
        with (FIGURES / "latency_summary.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=latency_rows[0].keys()); w.writeheader(); w.writerows(latency_rows)
        fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")
        for row in latency_rows:
            method = row["method"]
            r5 = next((float(r["mean"]) for r in aggregate if r["method"] == method and r["metric"] == "recall@5"), None)
            if r5 is not None:
                ax.scatter(float(row["mean"]), r5, s=42)
                ax.annotate(method.replace("_", " "), (float(row["mean"]), r5), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set(title="Recall@5 et latence moyenne — dev", xlabel="Latence moyenne rapportée (ms)", ylabel="Recall@5", ylim=(0, 1.03)); ax.grid(alpha=.25)
        fig.tight_layout(); fig.savefig(FIGURES / "relevance_latency_tradeoff.png", dpi=300, facecolor="white"); plt.close(fig)

    # OOS best dense scores: reuse Colab query vectors and current BGE FAISS index.
    with zipfile.ZipFile(ZIP) as z:
        manifest = json.loads(z.read("benchmark_output_manifest.json"))
        questions = [json.loads(line) for line in z.read("questions.jsonl").decode("utf-8").splitlines() if line]
        raw = z.read("bge_m3.npy")
    if manifest.get("mode") != "exploratory_dev" or manifest.get("splits") != {"dev": 36, "test": 0}:
        raise ValueError("Bundle vecteurs non dev-only")
    if hashlib.sha256(raw).hexdigest() != manifest["files"]["bge_m3.npy"]["sha256"]:
        raise ValueError("SHA-256 incorrect pour les vecteurs BGE-M3")
    matrix = np.load(io.BytesIO(raw), allow_pickle=False)
    if matrix.shape != (36, 1024) or not np.isfinite(matrix).all():
        raise ValueError("Matrice BGE-M3 incompatible")
    ix = faiss.read_index(str(INDEX_DIR / "bge_m3.faiss"))
    qids = [q["question_id"] for q in questions]
    oos_idx = [i for i, q in enumerate(questions) if not q["answerable"]]
    ans_idx = [i for i, q in enumerate(questions) if q["answerable"]]
    scores, positions = ix.search(np.ascontiguousarray(matrix, dtype=np.float32), 1)
    score_rows = [{"question_id": qids[i], "answerable": questions[i]["answerable"], "best_cosine": float(scores[i, 0]), "top1_row": int(positions[i, 0])} for i in range(36)]
    with (RESULTS / "oos_bge_score_analysis.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=score_rows[0].keys()); w.writeheader(); w.writerows(score_rows)
    positive_scores = [score_rows[i]["best_cosine"] for i in ans_idx]
    negative_scores = [score_rows[i]["best_cosine"] for i in oos_idx]
    thresholds = sorted(set(positive_scores + negative_scores))
    threshold_rows = []
    for threshold in thresholds:
        tp = sum(s >= threshold for s in positive_scores)
        fn = len(positive_scores) - tp
        tn = sum(s < threshold for s in negative_scores)
        fp = len(negative_scores) - tn
        threshold_rows.append({"threshold": threshold, "sensitivity": tp / len(positive_scores), "specificity": tn / len(negative_scores), "true_positive": tp, "false_negative": fn, "true_negative": tn, "false_positive": fp})
    with (RESULTS / "oos_bge_threshold_sweep_dev_only.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=threshold_rows[0].keys()); w.writeheader(); w.writerows(threshold_rows)
    # No threshold is selected. Distribution plot is descriptive only.
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
    ax.boxplot([[score_rows[i]["best_cosine"] for i in ans_idx], [score_rows[i]["best_cosine"] for i in oos_idx]], tick_labels=["Answerable (n=30)", "Hors périmètre (n=6)"])
    ax.set(title="Meilleur score cosinus BGE-M3 sur dev", ylabel="Similarité cosinus (pas une probabilité)"); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(FIGURES / "oos_score_distributions.png", dpi=300, facecolor="white"); plt.close(fig)

    print(f"Figures enregistrées : {FIGURES}")
    print(f"Analyse OOS BGE-M3 : {RESULTS / 'oos_bge_score_analysis.csv'}")
    print("Aucun seuil de refus n’est recommandé automatiquement; examiner le chevauchement et n=6.")


if __name__ == "__main__":
    main()
