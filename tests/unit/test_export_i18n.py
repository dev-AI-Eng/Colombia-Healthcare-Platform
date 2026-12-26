"""The English map for downloaded files stays complete.

`export_i18n.t()` is keyed on the Spanish label, so a label added to any of the
builders' dictionaries without an English entry degrades silently to Spanish in
an English file. This test fails instead: it collects every fixed label the file
builders route through `t()` and asserts each has an English translation.

It covers the enumerable surface -- the label dictionaries, the audit headings,
the rate/doctor formulas, and the composed "Canceladas por <side>" headers. The
inline `_head("...")` column labels and `tr(es, en)` literals carry both
languages at their call site, so they cannot drift; representative ones are
checked live in test_report_downloads/test_audit_export.
"""

from __future__ import annotations

from src.api.review import audit, reporting
from src.api.review.export_i18n import _EN
from src.scheduling.reporting import DOCTOR_FORMULAS, FORMULAS


def _translatable_labels() -> set[str]:
    labels: set[str] = set(audit.HEADINGS)
    for mapping in (
        audit.ACTION_ES,
        audit.ACTOR_KIND_ES,
        audit.ACTOR_ES,
        audit.RESOURCE_ES,
        audit.REPORT_ES,
        audit.DETAIL_ES,
        audit.WORDS_ES,  # includes the lowercased export reasons
        reporting._FIGURE_ES,
        reporting._PCT_ES,
        reporting._SIDE_ES,
        FORMULAS,
        DOCTOR_FORMULAS,
    ):
        labels |= set(mapping.values())
    # The doctor table builds one header per cancellation side by composition.
    labels |= {f"Canceladas por {side}" for side in reporting._SIDE_ES.values()}
    return labels


def test_every_translatable_label_has_an_english_entry() -> None:
    missing = sorted(es for es in _translatable_labels() if es not in _EN)
    assert missing == [], f"export_i18n._EN is missing English for: {missing}"


if __name__ == "__main__":
    test_every_translatable_label_has_an_english_entry()
    print("ok")
