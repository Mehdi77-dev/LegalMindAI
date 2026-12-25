"""Interface modulaire d'encodage de requêtes juridiques (Phase 5E).

Supporte deux modes :
1. ``SubprocessQueryEncoder`` : communique avec ``.venv_inference`` via un worker
   persistant (sans recharger le modèle entre deux questions).
2. ``PrecomputedQueryEncoder`` : permet d'injecter des vecteurs de questions
   précalculés sur Google Colab (pour E5 Base, BGE-M3 ou tests hors-ligne).
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from src.retrieval.vector_index import normalize_l2_vectors


MODEL_ALIASES = {
    "multilingual-e5-small": "multilingual_e5_small",
    "intfloat/multilingual-e5-small": "multilingual_e5_small",
    "multilingual_e5_small": "multilingual_e5_small",
    "multilingual-e5-base": "multilingual_e5_base",
    "intfloat/multilingual-e5-base": "multilingual_e5_base",
    "multilingual_e5_base": "multilingual_e5_base",
    "bge-m3": "bge_m3",
    "BAAI/bge-m3": "bge_m3",
    "bge_m3": "bge_m3",
}


def resolve_model_key(model_name: str) -> str:
    """Normalise un nom ou alias de modèle vers la clé canonique."""
    key = MODEL_ALIASES.get(model_name.strip())
    if not key:
        raise ValueError(
            f"Modèle inconnu : {model_name!r}. Modèles supportés : {sorted(set(MODEL_ALIASES.values()))}"
        )
    return key


@dataclass
class EncodedQueryResult:
    """Résultat structuré de l'encodage d'une requête."""

    model_key: str
    model_id: str
    commit_hash: str
    vector: np.ndarray
    dim: int
    token_count: int | None
    load_time_s: float
    encode_time_s: float
    rss_mb: float | None = None
    reused_loaded_model: bool = False


class BaseQueryEncoder(Protocol):
    model_key: str
    model_id: str
    commit_hash: str
    dim: int

    def encode_query(self, query: str) -> EncodedQueryResult: ...

    def close(self) -> None: ...


class SubprocessQueryEncoder:
    """Encodeur persistant communiquant avec ``.venv_inference``."""

    def __init__(
        self,
        model_name: str = "multilingual-e5-small",
        project_root: Path | None = None,
        inference_python: Path | None = None,
        revisions_yaml: Path | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.model_key = resolve_model_key(model_name)
        self.revisions_yaml = revisions_yaml or (self.project_root / "configs" / "model_revisions.yaml")
        self.inference_python = inference_python or (
            self.project_root / ".venv_inference" / "Scripts" / "python.exe"
        )

        cfg = yaml.safe_load(self.revisions_yaml.read_text(encoding="utf-8"))["model_revisions"]["models"]
        mcfg = cfg[self.model_key]
        self.model_id: str = str(mcfg["model_id"])
        self.commit_hash: str = str(mcfg["commit_hash"])
        self.dim: int = int(mcfg["dimension"])

        self._proc: subprocess.Popen[str] | None = None
        self._load_time_s: float = 0.0
        self._ready_info: dict[str, Any] = {}

    def _ensure_started(self) -> bool:
        """Démarre le worker persistant si nécessaire. Retourne True si déjà chargé."""
        if self._proc is not None and self._proc.poll() is None:
            return True

        if not self.inference_python.exists():
            raise FileNotFoundError(
                f"Interpréteur d'inférence introuvable : {self.inference_python}. "
                "Veuillez créer .venv_inference avant l'inférence locale."
            )

        self._proc = subprocess.Popen(
            [
                str(self.inference_python),
                "-m",
                "src.retrieval.inference_worker",
                self.model_key,
                str(self.revisions_yaml),
            ],
            cwd=str(self.project_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Échec du démarrage du worker d'inférence : {err}")

        ready = json.loads(ready_line)
        if ready.get("status") != "ready":
            raise RuntimeError(f"Réponse inattendue du worker : {ready}")
        if ready.get("commit_hash") != self.commit_hash:
            raise ValueError(
                f"Révision chargée ({ready.get('commit_hash')}) != attendue ({self.commit_hash})"
            )
        self._ready_info = ready
        self._load_time_s = float(ready.get("load_time_s", 0.0))
        return False

    def encode_texts(self, texts: list[str], role: str = "query") -> dict[str, Any]:
        """Encode une liste de textes (``query`` ou ``passage``) sans recharger le modèle."""
        for t in texts:
            if not isinstance(t, str) or not t.strip():
                raise ValueError("La requête ou le passage ne peut pas être vide.")

        reused = self._ensure_started()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None

        self._proc.stdin.write(json.dumps({"texts": texts, "role": role}, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

        resp_line = self._proc.stdout.readline()
        if not resp_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Le worker d'inférence s'est arrêté de façon inattendue : {err}")

        resp = json.loads(resp_line)
        if resp.get("status") != "ok":
            raise ValueError(resp.get("error", "Erreur inconnue du worker d'inférence."))

        vecs = normalize_l2_vectors(np.asarray(resp["vectors"], dtype=np.float32))
        if vecs.shape[1] != self.dim:
            raise ValueError(f"Dimension reçue ({vecs.shape[1]}) != attendue ({self.dim}).")

        return {
            "vectors": vecs,
            "token_counts": resp["token_counts"],
            "load_time_s": 0.0 if reused else self._load_time_s,
            "encode_time_s": float(resp["encode_time_s"]),
            "rss_mb": resp.get("rss_mb"),
            "reused_loaded_model": reused,
        }

    def encode_query(self, query: str) -> EncodedQueryResult:
        """Encode une question juridique avec le préfixe ``query: `` si requis."""
        res = self.encode_texts([query], role="query")
        return EncodedQueryResult(
            model_key=self.model_key,
            model_id=self.model_id,
            commit_hash=self.commit_hash,
            vector=res["vectors"][0],
            dim=self.dim,
            token_count=int(res["token_counts"][0]),
            load_time_s=res["load_time_s"],
            encode_time_s=res["encode_time_s"],
            rss_mb=res["rss_mb"],
            reused_loaded_model=res["reused_loaded_model"],
        )

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                assert self._proc.stdin is not None
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
        self._proc = None


class PrecomputedQueryEncoder:
    """Encodeur utilisant des vecteurs de requêtes précalculés (ex. générés sur Colab)."""

    def __init__(
        self,
        model_name: str,
        precomputed_vectors: dict[str, np.ndarray],
        revisions_yaml: Path | None = None,
    ) -> None:
        root = Path(__file__).resolve().parents[2]
        rev_path = revisions_yaml or (root / "configs" / "model_revisions.yaml")
        cfg = yaml.safe_load(rev_path.read_text(encoding="utf-8"))["model_revisions"]["models"]
        self.model_key = resolve_model_key(model_name)
        mcfg = cfg[self.model_key]
        self.model_id: str = str(mcfg["model_id"])
        self.commit_hash: str = str(mcfg["commit_hash"])
        self.dim: int = int(mcfg["dimension"])
        self._vectors = precomputed_vectors

    def encode_query(self, query: str) -> EncodedQueryResult:
        if not query or not query.strip():
            raise ValueError("La question ne peut pas être vide.")
        key = query.strip()
        if key not in self._vectors:
            raise KeyError(f"Vecteur précalculé absent pour la question : {key!r}")
        vec = normalize_l2_vectors(np.asarray(self._vectors[key], dtype=np.float32).reshape(1, -1))[0]
        if vec.shape[0] != self.dim:
            raise ValueError(f"Dimension invalide ({vec.shape[0]} != {self.dim}).")
        return EncodedQueryResult(
            model_key=self.model_key,
            model_id=self.model_id,
            commit_hash=self.commit_hash,
            vector=vec,
            dim=self.dim,
            token_count=None,
            load_time_s=0.0,
            encode_time_s=0.0,
            rss_mb=None,
            reused_loaded_model=True,
        )

    def close(self) -> None:
        return None
