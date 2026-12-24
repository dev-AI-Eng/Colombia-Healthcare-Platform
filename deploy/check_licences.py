"""Fail when something installed has a licence the client could not accept.

    python deploy/check_licences.py     # with the Python that has the packages

The scope promises code without copyleft obligations. A licence of the GPL family passes
only by being named here, with the reason; a package that declares nothing fails too.
"""

from __future__ import annotations

import re
import sys
from importlib.metadata import Distribution, distributions

#: Package: why it may stay.
ACCEPTED = {
    "psycopg": "LGPL-3.0: imported and not modified, which obliges to nothing",
    "psycopg-binary": "LGPL-3.0: the same",
    "psycopg-pool": "LGPL-3.0: the same",
}
COPYLEFT = re.compile(r"\b(A|L)?GPL|GNU |Affero|MPL-?1|EUPL|CC-BY-SA|SSPL|BUSL", re.IGNORECASE)


def licence(package: Distribution) -> str:
    """What the package says of itself: the modern field, the classifiers, the old field."""
    meta = package.metadata
    named = [line for line in meta.get_all("Classifier", []) if line.startswith("License ::")]
    # The old field sometimes holds the whole text; its first line is the name.
    old = (meta.get("License") or "").strip().splitlines()[:1]
    return "; ".join(filter(None, [meta.get("License-Expression"), *named, *old]))


def main() -> int:
    problems = []
    for package in sorted(distributions(), key=lambda each: each.metadata["Name"].lower()):
        name, text = package.metadata["Name"], licence(package)
        if name in ACCEPTED or name == "clinic-scheduler":
            continue
        if not text or text.upper() == "UNKNOWN":
            problems.append(f"{name}: declares no licence")
        elif COPYLEFT.search(text) and not re.search(r"\bOR\b.*(MIT|BSD|Apache)", text):
            problems.append(f"{name}: {text}")
    print("\n".join(problems) or "Every licence is acceptable.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
