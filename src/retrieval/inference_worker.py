"""Worker persistant d'encodage CPU exécuté dans ``.venv_inference``.

Reçoit des requêtes JSON sur ``stdin`` (une par ligne) et renvoie le vecteur
``float32`` normalisé L2 (sous forme de liste JSON) sur ``stdout``, sans jamais
recharger le modèle entre deux requêtes.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import yaml
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer


def _load_pinned_model(model_key: str, revisions_yaml: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(revisions_yaml.read_text(encoding="utf-8"))["model_revisions"]["models"]
    if model_key not in cfg:
        raise ValueError(f"Modèle inconnu dans model_revisions.yaml : {model_key}")
    mcfg = cfg[model_key]
    commit_hash = str(mcfg["commit_hash"])
    if not commit_hash or len(commit_hash) != 40:
        raise ValueError(f"Commit hash invalide pour {model_key} : {commit_hash!r}")
    if model_key != "multilingual_e5_small":
        raise ValueError(
            f"Seul 'multilingual_e5_small' est autorisé en inférence locale (reçu {model_key})."
        )

    t0 = time.perf_counter()
    snap_dir = snapshot_download(repo_id=mcfg["model_id"], revision=commit_hash)
    if commit_hash not in str(snap_dir):
        raise RuntimeError(f"Snapshot chargé incohérent : {snap_dir}")
    tok = AutoTokenizer.from_pretrained(snap_dir, local_files_only=True, use_fast=True)
    model = SentenceTransformer(snap_dir, device="cpu")
    model.eval()
    load_time_s = round(time.perf_counter() - t0, 4)

    return {
        "model_key": model_key,
        "model_id": mcfg["model_id"],
        "commit_hash": commit_hash,
        "snapshot_dir": str(snap_dir),
        "tokenizer": tok,
        "model": model,
        "query_prefix": str(mcfg["prefixes"]["query"]),
        "passage_prefix": str(mcfg["prefixes"]["passage"]),
        "max_seq_length": int(mcfg["max_seq_length_tokens"]),
        "dim": int(mcfg["dimension"]),
        "load_time_s": load_time_s,
    }


def _encode_texts(state: dict[str, Any], texts: list[str], role: str = "query") -> dict[str, Any]:
    prefix = state["query_prefix"] if role == "query" else state["passage_prefix"]
    tok = state["tokenizer"]
    max_len = state["max_seq_length"]

    formatted = []
    token_counts = []
    for t in texts:
        if not t or not t.strip():
            raise ValueError("Impossible d'encoder un texte vide.")
        full_t = f"{prefix}{t.strip()}" if prefix else t.strip()
        tok_ids = tok.encode(full_t, add_special_tokens=True, truncation=False)
        if len(tok_ids) > max_len:
            raise ValueError(
                f"Texte trop long ({len(tok_ids)} tokens > limite {max_len}) : troncature silencieuse interdite."
            )
        formatted.append(full_t)
        token_counts.append(len(tok_ids))

    t0 = time.perf_counter()
    with torch.inference_mode():
        vecs = state["model"].encode(
            formatted,
            batch_size=min(16, len(formatted)),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    encode_time_s = round(time.perf_counter() - t0, 6)

    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != state["dim"]:
        raise ValueError(f"Dimension inattendue : {arr.shape[1]} != {state['dim']}")
    if not np.isfinite(arr).all():
        raise ValueError("Valeurs NaN ou Inf produites lors de l'encodage.")

    proc = psutil.Process()
    rss_mb = round(proc.memory_info().rss / (1024 ** 2), 2)

    return {
        "status": "ok",
        "vectors": arr.tolist(),
        "token_counts": token_counts,
        "encode_time_s": encode_time_s,
        "rss_mb": rss_mb,
        "dtype": "float32",
        "device": "cpu",
    }


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: python -m src.retrieval.inference_worker <model_key> <revisions_yaml>\n")
        return 2

    model_key = sys.argv[1]
    revisions_yaml = Path(sys.argv[2])
    state = _load_pinned_model(model_key, revisions_yaml)

    proc = psutil.Process()
    ready_payload = {
        "status": "ready",
        "model_key": state["model_key"],
        "model_id": state["model_id"],
        "commit_hash": state["commit_hash"],
        "snapshot_dir": state["snapshot_dir"],
        "dim": state["dim"],
        "load_time_s": state["load_time_s"],
        "rss_mb": round(proc.memory_info().rss / (1024 ** 2), 2),
        "torch_version": torch.__version__,
    }
    sys.stdout.write(json.dumps(ready_payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "shutdown":
            sys.stdout.write(json.dumps({"status": "bye"}) + "\n")
            sys.stdout.flush()
            break
        try:
            texts = req.get("texts") or [req["text"]]
            role = req.get("role", "query")
            resp = _encode_texts(state, texts, role=role)
        except Exception as exc:
            resp = {"status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
