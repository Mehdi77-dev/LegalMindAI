"""Tests unitaires de validation de l'environnement (Phase 1 — LegalMind AI)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"


def _flatten_paths(node: Any) -> list[str]:
    """Extrait récursivement tous les chemins déclarés dans un dictionnaire YAML."""
    collected: list[str] = []
    if isinstance(node, dict):
        for value in node.values():
            collected.extend(_flatten_paths(value))
    elif isinstance(node, str):
        collected.append(node)
    return collected


def test_python_version_compatible() -> None:
    """Vérifie que l'interpréteur actif est Python 3.11 ou supérieur."""
    assert sys.version_info >= (3, 11), f"Version Python non supportée : {sys.version}"


def test_running_in_project_venv() -> None:
    """Vérifie que pytest s'exécute dans l'environnement virtuel .venv du projet."""
    assert sys.prefix != sys.base_prefix, "Aucun environnement virtuel actif."
    assert ".venv" in Path(sys.executable).resolve().parts


def test_required_packages_importable() -> None:
    """Vérifie que les dépendances légères de Phase 1 sont importables."""
    modules = [
        "requests",
        "bs4",
        "pymupdf",
        "pandas",
        "dotenv",
        "pydantic",
        "yaml",
        "tqdm",
        "pytest",
    ]
    for module_name in modules:
        imported = importlib.import_module(module_name)
        assert imported is not None


def test_project_config_valid() -> None:
    """Vérifie la structure et les valeurs clés de configs/project.yaml."""
    assert CONFIG_PATH.is_file(), "Le fichier configs/project.yaml est manquant."
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    assert config["project"]["name"] == "LegalMind AI"
    assert config["project"]["country"] == "Maroc"
    assert config["project"]["initial_language"] == "fr"
    assert config["project"]["seed"] == 42

    domains = [item["label"] for item in config["legal_domains"]["initial"]]
    assert "Droit du travail" in domains
    assert "Obligations et contrats" in domains
    assert "Protection du consommateur" in domains


def test_project_directories_exist_and_relative() -> None:
    """Vérifie que tous les chemins configurés sont relatifs et existent."""
    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    for rel_path_str in _flatten_paths(config["paths"]):
        rel_path = Path(rel_path_str)
        assert not rel_path.is_absolute(), f"Chemin absolu interdit : {rel_path_str}"
        assert (PROJECT_ROOT / rel_path).is_dir(), f"Dossier manquant : {rel_path_str}"


def test_src_packages_have_init() -> None:
    """Vérifie la présence des fichiers __init__.py dans src/."""
    expected_packages = [
        PROJECT_ROOT / "src",
        PROJECT_ROOT / "src" / "ingestion",
        PROJECT_ROOT / "src" / "preprocessing",
        PROJECT_ROOT / "src" / "retrieval",
        PROJECT_ROOT / "src" / "generation",
        PROJECT_ROOT / "src" / "evaluation",
    ]
    for pkg_dir in expected_packages:
        assert (pkg_dir / "__init__.py").is_file(), f"__init__.py manquant dans {pkg_dir}"
