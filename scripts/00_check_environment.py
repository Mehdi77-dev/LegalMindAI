"""Script de vérification de l'environnement d'exécution de LegalMind AI.

Vérifie la version de Python, l'activation de l'environnement virtuel .venv,
l'importation des dépendances initiales, la validité de configs/project.yaml
et l'existence de l'arborescence du projet.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"

REQUIRED_MODULES = [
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


def check_python_version() -> bool:
    """Vérifie que la version de Python est compatible (>= 3.11)."""
    version = sys.version_info
    is_valid = version.major == 3 and version.minor >= 11
    status = "OK" if is_valid else "ERREUR"
    print(f"[{status}] Python : {version.major}.{version.minor}.{version.micro}")
    return is_valid


def check_virtual_environment() -> bool:
    """Vérifie que le script s'exécute dans l'environnement virtuel .venv."""
    in_venv = sys.prefix != sys.base_prefix
    exe_path = Path(sys.executable).resolve()
    uses_project_venv = ".venv" in exe_path.parts
    is_valid = in_venv and uses_project_venv
    status = "OK" if is_valid else "ERREUR"
    print(f"[{status}] Environnement virtuel : {exe_path} (actif={in_venv})")
    return is_valid


def check_dependencies() -> bool:
    """Vérifie que toutes les dépendances initiales sont importables."""
    all_ok = True
    for module_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "version non exposée")
            print(f"[OK] Import '{module_name}' ({version})")
        except Exception as exc:  # noqa: BLE001
            print(f"[ERREUR] Import '{module_name}' impossible : {exc}")
            all_ok = False
    return all_ok


def _flatten_paths(node: Any) -> list[str]:
    """Extrait récursivement tous les chemins déclarés dans la configuration YAML."""
    collected: list[str] = []
    if isinstance(node, dict):
        for value in node.values():
            collected.extend(_flatten_paths(value))
    elif isinstance(node, str):
        collected.append(node)
    return collected


def check_config_and_paths() -> bool:
    """Vérifie la validité de configs/project.yaml et l'existence des dossiers."""
    if not CONFIG_PATH.exists():
        print(f"[ERREUR] Fichier de configuration introuvable : {CONFIG_PATH}")
        return False

    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        print(f"[ERREUR] YAML invalide dans {CONFIG_PATH} : {exc}")
        return False

    if not isinstance(config, dict) or "project" not in config or "paths" not in config:
        print("[ERREUR] Structure YAML incomplète (clés 'project' ou 'paths' manquantes).")
        return False

    project_name = config["project"].get("name")
    print(f"[OK] Configuration YAML valide — Projet : {project_name}")

    all_paths_ok = True
    for rel_path_str in _flatten_paths(config["paths"]):
        rel_path = Path(rel_path_str)
        if rel_path.is_absolute():
            print(f"[ERREUR] Chemin absolu interdit dans la config : {rel_path_str}")
            all_paths_ok = False
            continue
        target = PROJECT_ROOT / rel_path
        if not target.is_dir():
            print(f"[ERREUR] Dossier manquant : {target}")
            all_paths_ok = False
        else:
            print(f"[OK] Dossier présent : {rel_path_str}")

    return all_paths_ok


def main() -> int:
    """Point d'entrée principal de la vérification d'environnement."""
    print("=== Vérification de l'environnement LegalMind AI ===")
    checks = [
        check_python_version(),
        check_virtual_environment(),
        check_dependencies(),
        check_config_and_paths(),
    ]
    if all(checks):
        print("=== SUCCÈS : Environnement prêt pour la Phase 1 ===")
        return 0

    print("=== ÉCHEC : Certaines vérifications ont échoué ===")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
