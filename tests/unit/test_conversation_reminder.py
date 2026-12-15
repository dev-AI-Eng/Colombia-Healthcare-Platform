"""The reminder, from the client's reference of 9 December, and how its numbers are read."""

from __future__ import annotations

import datetime as dt

import pytest

from src.conversation import templates as T
from src.conversation.classify import reminder_option
from src.conversation.facts import VerifiedFacts
from src.conversation.state import Intent
from src.conversation.validator import MessageKind, validate
from src.core.timezones import BOGOTA


def _facts() -> VerifiedFacts:
    return VerifiedFacts(
        patient_given_name="María",
        clinic_name="Clínica Ejemplo",
        specialty="Medicina General",
        doctor_name="Juan Gómez",
        appointment_starts_at=dt.datetime(2026, 12, 15, 8, 0, tzinfo=BOGOTA),
        appointment_duration_minutes=20,
        arrive_minutes_early=30,
        clinic_note="Si tiene exámenes o imágenes previas, tráigalos.",
    )


def test_the_full_reminder_follows_the_clients_reference() -> None:
    text = T.render_reminder(_facts(), detail="full")

    assert text == (
        "Señor(a) María, le saluda el asistente virtual de Clínica Ejemplo. "
        "Tiene una cita con estos detalles: Especialidad: Medicina General. "
        "Médico(a): Juan Gómez. Fecha: martes 15 de diciembre. Hora: 8:00 a.m. "
        "Recuerde llegar 30 minutos antes. Si tiene exámenes o imágenes previas, tráigalos.\n"
        "Responda con el número de su opción:\n"
        "1 - Confirmo mi asistencia.\n"
        "2 - No podré asistir.\n"
        "3 - Deseo reprogramar mi cita."
    )


def test_the_default_reminder_names_no_patient_specialty_or_doctor() -> None:
    """Until counsel answers, nothing that can reveal a condition travels."""
    text = T.render_reminder(_facts())

    assert "María" not in text and "Medicina General" not in text and "Juan Gómez" not in text
    assert "martes 15 de diciembre a las 8:00 a.m." in text
    assert text.endswith("3 - Deseo reprogramar mi cita.")


@pytest.mark.parametrize("detail", ["full", "minimal"])
def test_both_versions_pass_the_deterministic_gate(detail: str) -> None:
    facts = _facts()

    verdict = validate(T.render_reminder(facts, detail=detail), facts, MessageKind.REMINDER)

    assert verdict.approved, verdict.findings


def test_a_reminder_without_its_time_cannot_be_rendered() -> None:
    with pytest.raises(T.MissingFact):
        T.render_reminder(VerifiedFacts(clinic_name="Clínica Ejemplo"))


@pytest.mark.parametrize(
    ("reply", "intent"),
    [
        ("1", Intent.CONFIRM),
        ("2", Intent.CANCEL),
        ("3", Intent.RESCHEDULE),
        ("opción 2", Intent.CANCEL),
        ("número tres", Intent.RESCHEDULE),
        ("la primera", Intent.CONFIRM),
        ("2 - No podré asistir", Intent.CANCEL),
        ("1 - Confirmo mi asistencia.", Intent.CONFIRM),
        ("3 - Deseo reprogramar mi cita", Intent.RESCHEDULE),
    ],
)
def test_the_three_options_are_read_as_one_clear_number(reply: str, intent: Intent) -> None:
    assert reminder_option(reply) is intent


@pytest.mark.parametrize(
    "reply",
    [
        "2 y 3",
        "no la 2",
        "el 2 no",
        "a las 2",
        "dos horas antes",
        "4",
        "0",
        "hola",
        "",
        "la segunda no",
    ],
)
def test_anything_that_is_not_one_clear_option_answers_nothing(reply: str) -> None:
    assert reminder_option(reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        "1 - No podré asistir",
        "2 - Confirmo mi asistencia.",
        "3 - No podré asistir",
        "1 - Deseo reprogramar mi cita",
    ],
)
def test_an_echoed_line_whose_number_and_label_disagree_answers_nothing(reply: str) -> None:
    """ "1 - No podré asistir" says confirm and cannot attend at once: nobody should guess."""
    assert reminder_option(reply) is None


def test_the_body_sent_to_meta_is_the_template_with_numbered_placeholders() -> None:
    assert T.meta_body(T.REMINDER_MINIMAL) == (
        "Le saluda el asistente virtual de {{1}}. Tiene una cita el {{2}} a las {{3}}. "
        "Recuerde llegar {{4}} minutos antes.{{5}}\n" + T.REMINDER_OPTIONS
    )


def test_the_parameters_follow_the_placeholders_and_come_from_verified_facts() -> None:
    minimal = T.meta_params(T.REMINDER_MINIMAL, _facts())
    full = T.meta_params(T.REMINDER, _facts())

    assert minimal == (
        "Clínica Ejemplo",
        "martes 15 de diciembre",
        "8:00 a.m.",
        "30",
        "Si tiene exámenes o imágenes previas, tráigalos.",
    )
    assert full[:4] == ("María", "Clínica Ejemplo", "Medicina General", "Juan Gómez")


def test_a_parameter_never_holds_a_line_break_or_a_run_of_spaces() -> None:
    """Meta rejects both inside a template variable."""
    facts = VerifiedFacts(
        clinic_name="Clínica   Ejemplo",
        appointment_starts_at=dt.datetime(2026, 12, 15, 8, 0, tzinfo=BOGOTA),
        appointment_duration_minutes=20,
        arrive_minutes_early=30,
        clinic_note="Traiga su orden.\nGracias.",
    )

    for value in T.meta_params(T.REMINDER_MINIMAL, facts):
        assert "\n" not in value and "  " not in value


def test_a_parameter_that_is_not_a_verified_fact_cannot_be_produced() -> None:
    with pytest.raises(T.MissingFact):
        T.meta_params(T.REMINDER, VerifiedFacts(clinic_name="Clínica Ejemplo"))


# ------------------------------------------------- the answer to "do you want to cancel?"

from src.conversation.classify import cancel_answer  # noqa: E402


@pytest.mark.parametrize(
    ("reply", "answer"),
    [
        ("1", True),
        ("opción 1", True),
        ("sí", True),
        ("Si, cancelar", True),
        ("cancelar", True),
        ("claro", True),
        ("2", False),
        ("opción dos", False),
        ("no", False),
        ("No, mantener", False),
        ("no cancelar", False),
        ("no quiero cancelar", False),
        ("mantener mi cita", False),
        ("dejar mi cita como está", False),
    ],
)
def test_the_answer_to_the_cancellation_question(reply: str, answer: bool) -> None:
    assert cancel_answer(reply) is answer


@pytest.mark.parametrize(
    "reply", ["", "hola", "tal vez", "si, no", "1 y 2", "3", "no la 1", "a las 2", "dos horas"]
)
def test_anything_else_answers_neither_and_so_cancels_nothing(reply: str) -> None:
    assert cancel_answer(reply) is None
