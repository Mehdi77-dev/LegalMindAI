"""Module de gestion des index vectoriels FAISS (Phase 5D).

Utilise ``faiss.IndexFlatIP`` sur vecteurs ``float32`` normalisés L2
afin d'obtenir une recherche exacte par similarité cosinus.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import faiss
import numpy as np


def configure_faiss_threads(num_threads: int = 4) -> int:
    """Fixe le nombre de threads OpenMP utilisés par FAISS."""
    if num_threads < 1:
        raise ValueError(f"num_threads doit être >= 1 (reçu {num_threads}).")
    faiss.omp_set_num_threads(int(num_threads))
    return int(num_threads)


def load_and_normalize_vectors(
    npy_path: Path,
    expected_dim: int | None = None,
    expected_count: int | None = None,
    norm_tolerance: float = 1e-5,
) -> np.ndarray:
    """Charge une matrice ``.npy`` sans pickle, crée une copie float32 contiguë et normalise L2."""
    if not npy_path.exists():
        raise FileNotFoundError(f"Matrice d'embeddings introuvable : {npy_path}")

    raw = np.load(npy_path, allow_pickle=False)
    if raw.ndim != 2:
        raise ValueError(f"Matrice 2D attendue pour {npy_path}, reçu {raw.ndim}D.")
    if expected_count is not None and raw.shape[0] != expected_count:
        raise ValueError(f"Nombre de vecteurs invalide : {raw.shape[0]} != {expected_count}")
    if expected_dim is not None and raw.shape[1] != expected_dim:
        raise ValueError(f"Dimension invalide : {raw.shape[1]} != {expected_dim}")
    if not np.isfinite(raw).all():
        raise ValueError(f"Valeurs NaN ou Inf détectées dans {npy_path}")

    arr = np.ascontiguousarray(raw.astype(np.float32, copy=True))
    return normalize_l2_vectors(arr, norm_tolerance=norm_tolerance)


def normalize_l2_vectors(vectors: np.ndarray, norm_tolerance: float = 1e-5) -> np.ndarray:
    """Normalise L2 une matrice 2D (ou vecteur 2D) en ``float32`` contigu sans modifier l'original."""
    arr = np.ascontiguousarray(np.array(vectors, dtype=np.float32, copy=True))
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Tableau 2D non vide attendu, reçu forme {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Valeurs NaN ou Inf interdites dans les vecteurs.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if (norms <= 1e-12).any():
        raise ValueError("Vecteur nul détecté : normalisation L2 impossible.")

    arr /= norms
    post_norms = np.linalg.norm(arr, axis=1)
    max_err = float(np.max(np.abs(post_norms - 1.0)))
    if max_err > norm_tolerance:
        raise ValueError(f"Erreur de normalisation L2 ({max_err}) > tolérance ({norm_tolerance}).")
    return arr


def build_flat_ip_index(vectors: np.ndarray) -> faiss.IndexFlatIP:
    """Construit un index exact ``faiss.IndexFlatIP`` à partir de vecteurs normalisés L2."""
    normed = normalize_l2_vectors(vectors)
    dim = int(normed.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(normed)
    if index.ntotal != normed.shape[0] or index.d != dim or not index.is_trained:
        raise RuntimeError("Échec de vérification post-construction de IndexFlatIP.")
    return index


def save_faiss_index(index: faiss.Index, output_path: Path) -> Path:
    """Sauvegarde atomiquement un index FAISS sur disque."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".faiss.tmp")
    faiss.write_index(index, str(tmp_path))
    tmp_path.replace(output_path)
    return output_path


def load_faiss_index(index_path: Path, expected_dim: int | None = None, expected_ntotal: int | None = None) -> faiss.Index:
    """Relit un index FAISS depuis le disque et valide ses métadonnées structurelles."""
    if not index_path.exists():
        raise FileNotFoundError(f"Index FAISS introuvable : {index_path}")
    try:
        index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise ValueError(f"Index FAISS invalide ou corrompu ({index_path}) : {exc}") from exc

    if expected_dim is not None and index.d != expected_dim:
        raise ValueError(f"Dimension FAISS incohérente : {index.d} != {expected_dim}")
    if expected_ntotal is not None and index.ntotal != expected_ntotal:
        raise ValueError(f"Nombre de vecteurs FAISS incohérent : {index.ntotal} != {expected_ntotal}")
    return index


def search_faiss_index(
    index: faiss.Index,
    query_vectors: np.ndarray,
    top_k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Exécute une recherche Top-K exacte après validation stricte des requêtes."""
    if top_k < 1:
        raise ValueError(f"top_k doit être >= 1 (reçu {top_k}).")
    if top_k > index.ntotal:
        raise ValueError(f"top_k ({top_k}) supérieur au nombre de vecteurs indexés ({index.ntotal}).")

    q = np.array(query_vectors, dtype=np.float32, copy=True)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if q.ndim != 2:
        raise ValueError(f"Requête 1D ou 2D attendue, reçu {q.ndim}D.")
    if q.shape[1] != index.d:
        raise ValueError(f"Dimension de requête invalide : {q.shape[1]} != index.d ({index.d}).")

    q_normed = normalize_l2_vectors(q)
    scores, indices = index.search(q_normed, int(top_k))
    return scores, indices


def compute_cosine_similarity_float64(vecs_a: np.ndarray, vecs_b: np.ndarray) -> np.ndarray:
    """Calcule la véritable similarité cosinus en ``float64`` (dot / (||a|| * ||b||)).

    Évite les dépassements > 1.0 dus au produit scalaire brut sur vecteurs
    imparfaitement normalisés (ex. cast depuis FP16), sans masquer par un clipping.
    """
    a = np.asarray(vecs_a, dtype=np.float64)
    b = np.asarray(vecs_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError(f"Formes incompatibles : {a.shape} vs {b.shape}")
    norms_a = np.linalg.norm(a, axis=1)
    norms_b = np.linalg.norm(b, axis=1)
    if (norms_a <= 1e-12).any() or (norms_b <= 1e-12).any():
        raise ValueError("Vecteur nul détecté dans le calcul de similarité cosinus.")
    return np.sum(a * b, axis=1) / (norms_a * norms_b)
