"""Check that setup.py declares valid PEP 508 install requirements."""
import ast
from pathlib import Path

import pytest
from packaging.requirements import Requirement


def test_setup_install_requires_valid():
    setup_py = Path(__file__).resolve().parents[2] / "setup.py"
    if not setup_py.is_file():
        pytest.skip("setup.py not present")

    tree = ast.parse(setup_py.read_text(encoding="utf-8"))
    install_reqs = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "install_reqs":
                    install_reqs = ast.literal_eval(node.value)
    assert isinstance(install_reqs, list) and len(install_reqs) > 0
    names = [Requirement(req).name.lower() for req in install_reqs]
    assert "requests" in names
