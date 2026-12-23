"""The messages the clinic starts, in the client's exact words, and how their numbers are read."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace

import pytest

from src.conversation import templates as T
from src.conversation.classify import answers_menu, menu_option
from src.conversation.facts import VerifiedFacts
from src.conversation.state import Intent
from src.conversation.validator import MessageKind, validate
from src.core.timezones import BOGOTA
from src.scheduling.models import Menu


def _facts() -> VerifiedFacts:
    return VerifiedFacts(
        patient_given_name="María",
        clinic_name="Clínica Ejemplo",
        specialty="Medicina General",
        doctor_name="Juan Gómez",
        appointment_starts_at=dt.datetime(2026, 12, 15, 8, 0, tzinfo=BOGOTA),
        appointment_duration_minutes=20,
        arrive_minutes_early=30,
        clinic_phone="+57 601 555 0101",
        location_name="Sede Norte",
        location_address="Calle 100 # 15-20",
    )


_DETAILS = (
    "tiene programada una cita médica para el martes 15 de diciembre a las 8:00 a.m. en "
    "Clínica Ejemplo:\n\n"
    "Especialidad: Medicina General\n"
    "Médico(a): Juan Gómez\n"
    "Sede: Sede Norte\n"
    "Dirección: Calle 100 # 15-20\n"
    "Teléfono: +57 601 555 0101\n\n"
    "Recuerde que debe asistir 30 minutos antes de su cita. Si tiene exámenes para revisión, "
    "por favor llévelos el día de su consulta.\n\n"
    "Favor asistir con documento de identidad y órdenes médicas, como también verificar si "
    "debe realizar copago para su cita.\n\n"
)
FIRST_TEXT = (
    "Señor(a) María, le saluda el asistente virtual de Clínica Ejemplo.\n\n"
    "Le informamos que " + _DETAILS + "Para nosotros es muy importante saber si podrá asistir. "
    "Por favor indíquenos cómo desea proceder:\n\n"
    "1 - Confirmo mi asistencia\n2 - No podré asistir\n3 - Deseo reprogramar mi cita\n\n"
    "¡Muchas gracias por su atención!"
)
REMINDER_TEXT = (
    "Señor(a) María, le saluda el asistente virtual de Clínica Ejemplo.\n\n"
    "Le recordamos que " + _DETAILS + "Por favor confirme su asistencia, o avísenos si se le "
    "presentó un imprevisto:\n\n"
    "1 - Confirmo mi asistencia\n2 - Cancelo mi cita\n\n"
    "¡Muchas gracias por su atención!"
)
SMS_TEXT = (
    "Clínica Ejemplo: Le recordamos que tiene una cita programada para el martes 15 de "
    "diciembre a las 8:00 a.m. Por favor responda nuestro mensaje de WhatsApp o llame al "
    "+57 601 555 0101. ¡Gracias!"
)
EMAIL_TEXT = (
    "Señor(a) María,\n\n"
    "Le saluda cordialmente el asistente virtual de Clínica Ejemplo.\n\n"
    "Le recordamos que tiene programada una cita para el martes 15 de diciembre a las "
    "8:00 a.m. en Clínica Ejemplo.\n\n"
    "Le enviamos un mensaje por WhatsApp para que confirme su asistencia o nos avise si se le "
    "presentó un imprevisto. Le agradecemos responderlo. Si prefiere, también puede llamarnos "
    "al +57 601 555 0101.\n\n"
    "¡Muchas gracias por su atención!"
)
RESCHEDULED_TEXT = (
    "Señor(a) María, su cita de Medicina General ha sido reagendada exitosamente para el "
    "martes 15 de diciembre a las 8:00 a.m. con Juan Gómez.\n\n"
    "Recuerde que debe asistir 30 minutos antes de su cita. Si tiene exámenes para revisión, "
    "por favor llévelos el día de su consulta.\n\n"
    "Calle 100 # 15-20. Teléfono: +57 601 555 0101"
)


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        (T.FIRST_MESSAGE, FIRST_TEXT),
        (T.REMINDER, REMINDER_TEXT),
        (T.SMS_REMINDER, SMS_TEXT),
        (T.EMAIL_REMINDER, EMAIL_TEXT),
        (T.RESCHEDULED, RESCHEDULED_TEXT),
        (
            T.INVALID_FIRST,
            "Señor(a) María, debe escoger solo una de las 3 opciones.\n\n" + FIRST_TEXT,
        ),
        (
            T.INVALID_REMINDER,
            "Señor(a) María, debe escoger solo una de las 2 opciones.\n\n" + REMINDER_TEXT,
        ),
    ],
)
def test_each_message_is_the_clients_text_and_passes_the_gate(template: str, expected: str) -> None:
    text = T.render(template, _facts())

    assert text == expected
    verdict = validate(text, _facts(), MessageKind.REMINDER)
    assert verdict.approved, verdict.findings


def test_the_approved_sentence_opens_no_door_for_another() -> None:
    """The gate lets the client's sentence about the order and the copay through, and nothing
    else that mentions either."""
    text = T.render(T.REMINDER, _facts())

    for invented in ("El copago es obligatorio.", "Debe traer la orden médica."):
        assert not validate(f"{text}\n{invented}", _facts(), MessageKind.REMINDER).approved


def test_a_doctor_the_records_do_not_hold_is_still_refused_on_its_own_line() -> None:
    text = T.render(T.REMINDER, _facts()).replace("Juan Gómez", "Carlos Pérez")

    assert not validate(text, _facts(), MessageKind.REMINDER).approved


def test_a_site_without_an_address_still_gets_its_message() -> None:
    facts = replace(_facts(), location_address=None)

    assert "Dirección: consulte con la clínica\n" in T.render(T.FIRST_MESSAGE, facts)
    assert T.render(T.RESCHEDULED, facts).endswith("\n\nTeléfono: +57 601 555 0101")


def test_a_reminder_without_its_time_cannot_be_rendered() -> None:
    with pytest.raises(T.MissingFact):
        T.render(T.REMINDER, VerifiedFacts(clinic_name="Clínica Ejemplo"))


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
    assert menu_option(reply, Menu.FIRST) is intent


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
    assert menu_option(reply, Menu.FIRST) is None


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
    assert menu_option(reply, Menu.FIRST) is None


@pytest.mark.parametrize(
    ("reply", "intent"),
    [
        ("1", Intent.CONFIRM),
        ("2", Intent.CANCEL),
        ("2 - Cancelo mi cita", Intent.CANCEL),
        ("3", None),
        ("3 - Deseo reprogramar mi cita", None),
        ("1 - Cancelo mi cita", None),
    ],
)
def test_the_reminder_has_two_options(reply: str, intent: Intent | None) -> None:
    assert menu_option(reply, Menu.REMINDER) is intent


@pytest.mark.parametrize(
    ("reply", "menu", "intent", "answers"),
    [
        ("cancelar", Menu.REMINDER, Intent.CANCEL, True),
        ("reprogramar", Menu.FIRST, Intent.RESCHEDULE, True),
        ("reprogramar", Menu.REMINDER, Intent.RESCHEDULE, False),
        ("gracias", Menu.FIRST, Intent.UNCLEAR, False),
        ("confirmo la 1 y la 2", Menu.FIRST, Intent.CONFIRM, False),
    ],
)
def test_words_answer_only_with_an_option_the_message_carries(
    reply: str, menu: Menu, intent: Intent, answers: bool
) -> None:
    assert answers_menu(reply, menu, intent) is answers


@pytest.mark.parametrize("template", [T.FIRST_MESSAGE, T.REMINDER])
def test_the_body_sent_to_meta_is_the_template_with_numbered_placeholders(template: str) -> None:
    body = T.meta_body(template)
    params = T.meta_params(template, _facts())

    assert "{{1}}, le saluda el asistente virtual de {{2}}." in body
    for number, value in enumerate(params, start=1):
        body = body.replace("{{" + str(number) + "}}", value)
    # What Meta delivers is what the gate read, word for word.
    assert body == T.render(template, _facts())
    # Meta's limit on a template body.
    assert len(body) <= 1024


def test_a_parameter_never_holds_a_line_break_or_a_run_of_spaces_or_nothing() -> None:
    """Meta rejects all three inside a template variable."""
    facts = replace(_facts(), clinic_name="Clínica   Ejemplo\nNorte", location_address=None)

    for value in T.meta_params(T.REMINDER, facts):
        assert value and "\n" not in value and "  " not in value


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
