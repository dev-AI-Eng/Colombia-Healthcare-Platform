"""What the exceptions of the dependency audit (.github/workflows/ci.yml) rest on."""

from __future__ import annotations

import ast
import re
import sys
import tomllib
from importlib.metadata import packages_distributions
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_nothing_here_uses_the_library_with_known_flaws_and_no_fix() -> None:
    """orjson is reached only through these two parts of LangGraph."""
    uses = re.compile(r"^\s*(import|from)\s+(orjson|langgraph_sdk|langgraph\.store)", re.MULTILINE)
    files = [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]
    assert len(files) > 100
    assert [str(file) for file in files if uses.search(file.read_text(encoding="utf-8"))] == []


def test_every_library_the_code_imports_is_declared() -> None:
    """A developer's machine has them all, through something else. The image has what is
    declared, and the first deployment found one that was not."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    # What the image installs (Dockerfile). `mapping` brings `onboarding`.
    installed = [*project["dependencies"], *extras["scheduling"], *extras["mapping"]]
    installed += extras["onboarding"]
    declared = {re.split(r"[\[<>=~!]", each)[0].lower() for each in installed}
    # FastAPI is Starlette; Faker is the seeder's, which production leaves out on purpose.
    declared |= {"starlette", "faker"}

    provided = packages_distributions()
    missing = set()
    for file in [ROOT / "main.py", *(ROOT / "src").rglob("*.py")]:
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in {each.split(".")[0] for each in names}:
                if name in sys.stdlib_module_names or name in ("src", "main"):
                    continue
                if not {each.lower() for each in provided.get(name, [name])} & declared:
                    missing.add(name)
    assert missing == set()
    assert "python-multipart" in declared, "FastAPI asks for it when it meets a form"


def test_the_exceptions_end_with_the_version_they_are_about() -> None:
    """A newer orjson in the lock means the exceptions have to be looked at again."""
    lock = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    excused = "PYSEC-2026-4403" in (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert excused == ("orjson==3.13.0" in lock)
