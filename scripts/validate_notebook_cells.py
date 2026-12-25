"""Syntax-check notebook code cells, excluding IPython magic commands.

This uses only the Python standard library and does not execute notebook code.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
import sys


MAGIC_LINE = re.compile(r"^\s*(?:%|!)(?:pip\b|conda\b|capture\b|time\b|matplotlib\b|load_ext\b|run\b).*$")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    checked = 0
    failures: list[str] = []
    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source_value = cell.get("source", "")
        source = "".join(source_value) if isinstance(source_value, list) else str(source_value)
        lines = source.splitlines(keepends=True)
        python_source = "".join("\n" if MAGIC_LINE.match(line) else line for line in lines)
        try:
            ast.parse(python_source, filename=f"{args.notebook}:cell-{index}")
        except SyntaxError as exc:
            failures.append(f"cell {index}, line {exc.lineno}: {exc.msg}")
        checked += 1
    if failures:
        print("Notebook cell syntax errors:", file=sys.stderr)
        print("\n".join(failures), file=sys.stderr)
        return 1
    print(f"Syntax OK: {checked} Python cells parsed; IPython magic lines excluded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
