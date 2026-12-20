"""Every notebook is valid and its code parses."""

import ast
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "paper").rglob("*.ipynb")) + sorted((ROOT / "examples").glob("*.ipynb"))


def test_notebooks_found():
    assert len(NOTEBOOKS) >= 15


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: str(p.relative_to(ROOT)))
def test_notebook_code_parses(path):
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    code = "\n\n".join("".join(cell["source"]) for cell in notebook["cells"]
                       if cell["cell_type"] == "code")
    ast.parse(code)
