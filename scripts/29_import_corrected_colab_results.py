"""Validate and stage corrected Colab output; do not rebuild FAISS indexes."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "multilingual_e5_small": (384, "614241f622f53c4eeff9890bdc4f31cfecc418b3"),
    "multilingual_e5_base": (768, "d128750597153bb5987e10b1c3493a34e5a4502a"),
    "bge_m3": (1024, "5617a9f61b028005a4858fdac845db406aefb181"),
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stage(bundle: Path, root: Path = ROOT) -> dict:
    output = root / "artifacts" / "versions" / "embeddings_v1.1.0_candidate"
    expected = {"canonical_chunks.jsonl", "retrieval_eligible.jsonl", "embedding_manifest.json"} | {
        f"{key}.npy" for key in MODELS
    }
    with zipfile.ZipFile(bundle) as zf:
        names = zf.namelist()
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Fichiers ZIP inattendus ou dupliqués")
        data = {name: zf.read(name) for name in names}
    manifest = json.loads(data["embedding_manifest.json"])
    if manifest["dataset_version"] != "1.1.0-candidate" or manifest["embedding_version"] != "v1.1.0-candidate":
        raise ValueError("Version incompatible")
    if manifest["input_bundle_sha256"] != digest(
        (root / "artifacts" / "colab" / "corpus_v1.1.0_candidate_input.zip").read_bytes()
    ):
        raise ValueError("Bundle d'entrée différent")
    for name in expected - {"embedding_manifest.json"}:
        info = manifest["files"].get(name)
        if not info or info["sha256"] != digest(data[name]) or info["size_bytes"] != len(data[name]):
            raise ValueError(f"Empreinte ou taille invalide : {name}")
    rows = [json.loads(line) for line in data["retrieval_eligible.jsonl"].decode("utf-8").splitlines() if line]
    local = (root / "data" / "versions" / "legal_articles_v1.1.0_candidate" / "retrieval_eligible.jsonl").read_bytes()
    if data["retrieval_eligible.jsonl"] != local or len(rows) != 1944:
        raise ValueError("Sous-corpus différent")
    chunks = [json.loads(line) for line in data["canonical_chunks.jsonl"].decode("utf-8").splitlines() if line]
    ids = {r["article_id"] for r in rows}
    if not chunks or len(chunks) != manifest["chunk_count"] or len({c["chunk_id"] for c in chunks}) != len(chunks):
        raise ValueError("Chunks invalides")
    if {c["parent_article_id"] for c in chunks} != ids or any(c["legal_domain"] == "consumer_protection" for c in chunks):
        raise ValueError("Couverture ou exclusion OCR invalide")
    for key, (dim, commit) in MODELS.items():
        info = manifest["models"].get(key)
        if not info or info["dimension"] != dim or info["commit_hash"] != commit:
            raise ValueError(f"Modèle incompatible : {key}")
        array = np.load(io.BytesIO(data[f"{key}.npy"]), allow_pickle=False)
        if array.shape != (len(chunks), dim) or array.dtype != np.float32 or not np.isfinite(array).all():
            raise ValueError(f"Matrice invalide : {key}")
        norms = np.linalg.norm(array.astype(np.float64), axis=1)
        if (norms <= 0).any() or not np.allclose(norms, 1.0, atol=1e-4):
            raise ValueError(f"Vecteurs non normalisés : {key}")
        del array, norms
    if output.exists():
        present = {path.name for path in output.iterdir() if path.is_file()}
        if present != expected or any((output / name).read_bytes() != data[name] for name in expected):
            raise FileExistsError(f"Version présente mais différente ou incomplète : {output}")
        return {"status": "already_imported", "output": str(output), "articles": len(rows), "chunks": len(chunks), "models": list(MODELS)}
    output.mkdir(parents=True)
    for name, blob in data.items():
        (output / name).write_bytes(blob)
    return {"status": "imported", "output": str(output), "articles": len(rows), "chunks": len(chunks), "models": list(MODELS)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    print(json.dumps(stage(args.bundle), ensure_ascii=False, indent=2))
