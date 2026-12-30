"""The sentence a clinic reads after an import: Spanish whose verb agrees with what it counts."""

import pytest

from src.api.onboarding.routes import _commit_summary


@pytest.mark.parametrize(
    ("imported", "not_imported", "expected"),
    [
        ({"patient": 1}, 0, "Se importó 1 paciente. 0 filas con errores no se importaron."),
        ({"patient": 2}, 1, "Se importaron 2 pacientes. 1 fila con errores no se importó."),
        (
            {"patient": 1, "doctor": 1},
            3,
            "Se importaron 1 paciente y 1 médico. 3 filas con errores no se importaron.",
        ),
        (
            {"doctor": 0, "patient": 1},
            0,
            "Se importó 1 paciente. 0 filas con errores no se importaron.",
        ),
        (
            {},
            2,
            "No se importó nada: todas las filas están por revisar o se excluyeron. "
            "2 filas con errores no se importaron.",
        ),
    ],
)
def test_the_summary_agrees_in_number(
    imported: dict[str, int], not_imported: int, expected: str
) -> None:
    assert _commit_summary(imported, not_imported=not_imported, updated=0) == expected
