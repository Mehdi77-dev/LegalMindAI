"""Colab only: rebuild common chunks and embeddings for dataset v1.1.0-candidate.

Run only after uploading corpus_v1.1.0_candidate_input.zip in notebook 07.
No local invocation is part of Phase 5F.1 bis.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main(input_zip: Path) -> Path:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers", "transformers", "huggingface-hub", "pyyaml", "numpy"])
    import numpy as np
    import torch
    import yaml
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    expected_names = {
        "retrieval_eligible.jsonl", "dataset_manifest.json", "model_revisions.yaml",
        "chunking_utils.py", "colab_rebuild_corrected_corpus.py", "source_bundle_manifest.json",
    }
    with zipfile.ZipFile(input_zip) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)) or set(names) != expected_names:
            raise ValueError("Archive d'entrée inattendue ou doublonnée")
        payload = {name: zf.read(name) for name in names}
    bundle_manifest = json.loads(payload["source_bundle_manifest.json"])
    if set(bundle_manifest["sha256"]) != expected_names - {"source_bundle_manifest.json"}:
        raise ValueError("Manifeste d'entrée incomplet")
    for name, digest in bundle_manifest["sha256"].items():
        if name not in payload or sha256(payload[name]) != digest:
            raise ValueError(f"SHA-256 invalide : {name}")
    dataset_manifest = json.loads(payload["dataset_manifest.json"])
    if dataset_manifest["dataset_version"] != "1.1.0-candidate":
        raise ValueError("Version de dataset inattendue")
    if dataset_manifest["output_sha256"]["retrieval_eligible.jsonl"] != sha256(payload["retrieval_eligible.jsonl"]):
        raise ValueError("Sous-corpus différent du manifeste dataset")
    rows = [json.loads(line) for line in payload["retrieval_eligible.jsonl"].decode("utf-8").splitlines() if line]
    ids = {row["article_id"] for row in rows}
    if len(rows) != 1944 or len(ids) != len(rows) or any(
        not row["eligible_for_reliable_retrieval"] or row["document_id"].startswith("CON_LAW_31_08") for row in rows
    ):
        raise ValueError("Sous-corpus éligible invalide")

    work = Path("/content/legalmind_corrected")
    work.mkdir(exist_ok=True)
    (work / "chunking_utils.py").write_bytes(payload["chunking_utils.py"])
    sys.path.insert(0, str(work))
    from chunking_utils import chunk_article_text, format_article_header, make_chunk_id

    cfg = yaml.safe_load(payload["model_revisions.yaml"])["model_revisions"]["models"]
    expected_commits = {
        "multilingual_e5_small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "multilingual_e5_base": "d128750597153bb5987e10b1c3493a34e5a4502a",
        "bge_m3": "5617a9f61b028005a4858fdac845db406aefb181",
    }
    for key, commit in expected_commits.items():
        if cfg[key]["commit_hash"] != commit or cfg[key]["tokenizer_revision"] != commit:
            raise ValueError(f"Révision non conforme : {key}")
    snapshots = {
        key: snapshot_download(repo_id=cfg[key]["model_id"], revision=commit)
        for key, commit in expected_commits.items()
    }
    tokenizers = {key: AutoTokenizer.from_pretrained(path, local_files_only=True) for key, path in snapshots.items()}

    # Shared canonical chunks, independent of the model used for final encoding.
    canonical = []
    for row in rows:
        header = format_article_header(row["document_id"], row["legal_domain"], str(row["article_number"]))
        segments = chunk_article_text(
            row["cleaned_article_text"], tokenizers["multilingual_e5_base"],
            max_tokens=384, overlap_tokens=64, strategy="legal_structure_aware",
            prefix="passage: ", header=header,
        )
        for part in segments:
            text = part["chunk_text"]
            if not text.startswith("passage: "):
                raise ValueError("Préfixe E5 absent du chunk")
            canonical.append({
                "chunk_id": make_chunk_id(row["article_id"], "legal_structure_aware_v110", part["chunk_index"]),
                "parent_article_id": row["article_id"],
                "document_id": row["document_id"],
                "legal_domain": row["legal_domain"],
                "canonical_text": text[len("passage: "):],
                "source_page_ids": row["source_page_ids"],
                "source_sha256": row["source_sha256"],
                "start_offset": part["start_offset"],
                "end_offset": part["end_offset"],
                "dataset_version": "1.1.0-candidate",
            })
    if len({c["chunk_id"] for c in canonical}) != len(canonical) or {c["parent_article_id"] for c in canonical} != ids:
        raise ValueError("Couverture ou identifiants des chunks invalides")
    if any(c["start_offset"] >= c["end_offset"] for c in canonical):
        raise ValueError("Chunk vide")

    output = work / "output"
    output.mkdir(exist_ok=True)
    (output / "canonical_chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in canonical) + "\n", encoding="utf-8"
    )
    (output / "retrieval_eligible.jsonl").write_bytes(payload["retrieval_eligible.jsonl"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_meta = {}
    for key in expected_commits:
        model_cfg = cfg[key]
        prefix = model_cfg["prefixes"]["passage"]
        inputs = [prefix + c["canonical_text"] for c in canonical]
        tokenizer = tokenizers[key]
        lengths = [len(tokenizer.encode(text, add_special_tokens=True, truncation=False)) for text in inputs]
        limit = int(model_cfg["max_seq_length_tokens"])
        if max(lengths) > limit:
            raise ValueError(f"Chunk trop long pour {key}: {max(lengths)} > {limit}")
        model = SentenceTransformer(snapshots[key], device=device)
        model.eval()
        if max(lengths) > model.max_seq_length:
            raise ValueError(f"Troncature possible dans {key}")
        with torch.inference_mode():
            raw = model.encode(inputs, batch_size=16, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False)
        if raw.shape != (len(canonical), int(model_cfg["dimension"])):
            raise ValueError(f"Dimensions invalides pour {key}: {raw.shape}")
        raw64 = raw.astype(np.float64)
        norms = np.linalg.norm(raw64, axis=1)
        if not np.isfinite(raw64).all() or not np.isfinite(norms).all() or (norms <= 0).any():
            raise ValueError(f"Vecteur invalide pour {key}")
        vectors = (raw64 / norms[:, None]).astype(np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError(f"Normalisation invalide pour {key}")
        buffer = io.BytesIO()
        np.save(buffer, vectors, allow_pickle=False)
        (output / f"{key}.npy").write_bytes(buffer.getvalue())
        model_meta[key] = {"model_id": model_cfg["model_id"], "commit_hash": expected_commits[key], "dimension": vectors.shape[1], "max_tokens_observed": max(lengths)}
        del model, raw, raw64, vectors
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    result_manifest = {
        "dataset_version": "1.1.0-candidate", "embedding_version": "v1.1.0-candidate",
        "article_count": len(rows), "chunk_count": len(canonical), "models": model_meta,
        "input_bundle_sha256": sha256(input_zip.read_bytes()), "files": {},
    }
    for file in output.iterdir():
        result_manifest["files"][file.name] = {"size_bytes": file.stat().st_size, "sha256": sha256(file.read_bytes())}
    (output / "embedding_manifest.json").write_text(json.dumps(result_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result_zip = work / "corrected_embedding_output.zip"
    with zipfile.ZipFile(result_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file in output.iterdir():
            zf.write(file, arcname=file.name)
    return result_zip


if __name__ == "__main__":
    from google.colab import files
    uploaded = files.upload()
    if len(uploaded) != 1:
        raise ValueError("Uploader une seule archive d'entrée")
    input_name = next(iter(uploaded))
    if Path(input_name).name != "corpus_v1.1.0_candidate_input.zip":
        raise ValueError("Nom d'archive inattendu")
    files.download(str(main(Path(input_name))))
