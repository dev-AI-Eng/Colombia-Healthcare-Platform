"""Pre-approved Spanish text, and the facts each piece is allowed to carry.

Two message classes exist (ADR-01a). Generated text goes generator → evaluator.
Templated text is wording a person approved once, with positional variables
filled by code, and it is gated by **provenance validation** instead: there is
no model in its path, so there is nothing for a judge to judge, and routing it
through one would introduce an LLM into a path that has none.

Everything here is templated. Each entry is a format string whose variables are
filled from `verified_facts` by `render`, so a template cannot state a fact
that no tool established — the same guarantee the generated path gets from the
provenance stage, obtained here by construction.

Wording is Spanish for Colombia (rule 10), and deliberately plain: these are
read by a patient on a cheap phone, often an elderly one. 12-hour times with
`a.m.`/`p.m.` per §7.

**These strings are not final.** Every one that WhatsApp will send has to be
submitted to Meta for template approval before M4 can use it (§9a), which takes
hours to days and can come back rejected. They are written here so M3's graph
is complete and testable; the wording is the client's to confirm.
"""

from __future__ import annotations

import string
from typing import Final

from src.conversation.facts import VerifiedFacts
from src.conversation.validator import ATTENDANCE_SENTENCE, MessageKind

#: A fact a template needs but `verified_facts` does not hold renders as this
#: rather than as "None". It never reaches a patient: `render` reports the
#: missing field and the graph escalates instead of sending.
MISSING: Final = "�"


# --------------------------------------------------------------------- bodies
#
# Named by what they tell the patient, not by the intent that produced them: a
# cancellation confirmed by the patient and one forced by the clinic read
# differently and are different templates.

#: The last two parts are the clinic's own and may be empty: its address, from
#: the site's record, and a note it configured. Each is a verified fact, so the
#: gate resolves every number and name in them like any other.
CONFIRMED: Final = (
    "Su cita quedó confirmada para el {date} a las {time} con {doctor}. "
    "Por favor llegue {arrive} minutos antes.{address_line}{note_line}"
)

CANCELLED: Final = (
    "Su cita fue cancelada. "
    "Si desea agendar una nueva, por favor llame a la clínica al {clinic_phone}."
)

#: Opens the list of dates; the dates and the numbered options are appended by
#: `render_offer`, because the count varies.
OFFER_INTRO: Final = (
    "Señor(a) {name}, a continuación se presentan las opciones disponibles para su cita "
    "de {specialty}, a partir del {first_date}:"
)
#: The second group of dates.
OFFER_MORE_INTRO: Final = (
    "Señor(a) {name}, a continuación otras fechas disponibles para {specialty}:"
)

#: The numbered choices that follow the dates, on the numbers after the last date: 6 and 7
#: after five dates. The second group is the last one and offers only "cancel", on 6 (the
#: client's decision of 29 December): no third group exists, so the closing message
#: (`NO_MORE_OFFERS`) answers only a patient who asks for more dates in writing.
#: `classify.offer_option` reads the reply against exactly this numbering.
OFFER_OTHER_DATES: Final = "Otras fechas disponibles"
OFFER_CANCEL: Final = "Cancelar la cita"

#: How to come prepared, shared by every message that names an appointment. The words are the
#: client's (December 2026).
_PREPARE: Final = (
    "Recuerde que debe asistir {arrive} minutos antes de su cita. Si tiene exámenes para "
    "revisión, por favor llévelos el día de su consulta."
)

#: Sent when the patient picks a date from the list. `{place_line}` is the site's address and
#: the clinic's phone, each only where the clinic recorded it.
RESCHEDULED: Final = (
    "Señor(a) {name}, su cita de {specialty} ha sido reagendada exitosamente para el {date} "
    "a las {time} con {doctor}.\n\n" + _PREPARE + "{place_line}"
)

#: Asked before any cancellation (9 December): one number or one tap cancels, and the agent
#: cannot book a new appointment afterwards. "1" and "2" here are read against this question
#: (`classify.cancel_answer`), ahead of any other meaning those digits have.
CANCEL_CONFIRM: Final = (
    "¿Desea cancelar su cita del {date} a las {time}?\n"
    "Responda con el número de su opción:\n"
    "1 - Sí, cancelar mi cita.\n"
    "2 - No, mantener mi cita."
)

CANCEL_KEPT: Final = "Su cita se mantiene para el {date} a las {time}."

_APPOINTMENT_DETAILS: Final = (
    "tiene programada una cita médica para el {date} a las {time} en {clinic}:\n\n"
    "Especialidad: {specialty}\n"
    "Médico(a): {doctor}\n"
    "Sede: {location}\n"
    "Dirección: {address}\n"
    "Teléfono: {clinic_phone}\n\n" + _PREPARE + "\n\n" + ATTENDANCE_SENTENCE + "\n\n"
)
_GREETING: Final = "Señor(a) {name}, le saluda el asistente virtual de {clinic}.\n\n"
_THANKS: Final = "¡Muchas gracias por su atención!"

#: The first message, sent as soon as the appointment is in the system. The client's text, and
#: the one Meta approves (`meta_body`). Its options are read by `classify.menu_option`, so a
#: tap on a button and a typed digit are the same reply.
FIRST_MESSAGE: Final = (
    _GREETING + "Le informamos que " + _APPOINTMENT_DETAILS + "Para nosotros es muy importante "
    "saber si podrá asistir. Por favor indíquenos cómo desea proceder:\n\n"
    "1 - Confirmo mi asistencia\n"
    "2 - No podré asistir\n"
    "3 - Deseo reprogramar mi cita\n\n" + _THANKS
)

#: The reminder, 48 and 24 hours ahead: the same message with two options.
REMINDER: Final = (
    _GREETING + "Le recordamos que " + _APPOINTMENT_DETAILS + "Por favor confirme su asistencia, "
    "o avísenos si se le presentó un imprevisto:\n\n"
    "1 - Confirmo mi asistencia\n"
    "2 - Cancelo mi cita\n\n" + _THANKS
)

#: An answer that is none of the options gets a warning and then the whole message again, until
#: the patient picks one (the client's rule).
_WARNING: Final = "Señor(a) {name}, debe escoger solo una de las "
INVALID_FIRST: Final = _WARNING + "3 opciones.\n\n" + FIRST_MESSAGE
INVALID_REMINDER: Final = _WARNING + "2 opciones.\n\n" + REMINDER
INVALID_CANCEL: Final = _WARNING + "2 opciones.\n\n" + CANCEL_CONFIRM
OFFER_WARNING: Final = _WARNING + "opciones de la lista."

#: The no-reply fallback (M4), sent when a WhatsApp message had no answer. Neither channel is
#: read for replies, so both send the patient back to WhatsApp or to the clinic's phone, and
#: neither names the specialty or the doctor: a text message or an inbox is read by whoever
#: holds the phone or the account.
SMS_REMINDER: Final = (
    "{clinic}: Le recordamos que tiene una cita programada para el {date} a las {time}. "
    "Por favor responda nuestro mensaje de WhatsApp o llame al {clinic_phone}. ¡Gracias!"
)
EMAIL_SUBJECT: Final = "Recordatorio de su cita en {clinic}"
EMAIL_REMINDER: Final = (
    "Señor(a) {name},\n\n"
    "Le saluda cordialmente el asistente virtual de {clinic}.\n\n"
    "Le recordamos que tiene programada una cita para el {date} a las {time} en {clinic}.\n\n"
    "Le enviamos un mensaje por WhatsApp para que confirme su asistencia o nos avise si se le "
    "presentó un imprevisto. Le agradecemos responderlo. Si prefiere, también puede llamarnos "
    "al {clinic_phone}.\n\n" + _THANKS
)

#: The links of a video consultation (M9). The doctor's names no patient: it travels by e-mail,
#: and the appointment is in the diary.
EMAIL_VIDEO_SUBJECT: Final = "Enlace para la consulta por video en {clinic}"
_VIDEO_LINK = (
    "Para entrar, abra este enlace a la hora de la cita:\n\n{video_link}\n\n"
    "El enlace es personal, por favor no lo comparta. Funciona desde un rato antes de la hora.\n\n"
)
EMAIL_VIDEO_PATIENT: Final = (
    "Señor(a) {name},\n\n"
    "Su consulta por video en {clinic} es el {date} a las {time}.\n\n"
    + _VIDEO_LINK
    + "Si no puede asistir o tiene alguna duda, llámenos al {clinic_phone}.\n\n"
    + _THANKS
)
EMAIL_VIDEO_DOCTOR: Final = (
    "Tiene una consulta por video en {clinic} el {date} a las {time}.\n\n" + _VIDEO_LINK
).rstrip()

#: The emergency-contact notice (M4). Nothing about the patient, the appointment or their
#: health: only who is writing and a number to call. Sent only where the patient's
#: authorization covers it.
EMERGENCY_CONTACT_NOTICE: Final = (
    "Le escribimos de {clinic}. Por favor comuníquese con la clínica al {clinic_phone}. Gracias."
)

#: ADR-23's exhaustion path. Carries no appointment facts at all, so it passes
#: the provenance stage whatever the state of `verified_facts` -- which is the
#: property that makes it a safe landing place when everything else failed.
STAFF_WILL_CALL: Final = (
    "Gracias por su mensaje. Un miembro del personal de la clínica se pondrá en contacto con usted."
)

#: The reply to a message the classifier cannot place (`Intent.UNCLEAR`). It
#: gives the clinic's number rather than promising a call: an unclear message
#: opens no staff case, so "someone will contact you" would be a promise
#: nobody keeps. Every reply that does promise one comes with a case.
NOT_UNDERSTOOD: Final = (
    "No logramos entender su mensaje. "
    "Si necesita ayuda con su cita, por favor llame a la clínica al {clinic_phone}."
)

#: Rule 5. A clinical question is never answered, in any form.
CLINICAL_TO_HUMAN: Final = (
    "Por su seguridad no podemos dar información médica por este medio. "
    "Un miembro del personal de la clínica se pondrá en contacto con usted."
)

#: ADR-18: the sender is on no binding. Says nothing about any patient, because
#: the clinic does not know who is writing -- naming a patient here would
#: disclose their data to a stranger.
UNKNOWN_SENDER: Final = (
    "No pudimos identificar este número en nuestros registros. "
    "Si necesita agendar o modificar una cita, por favor llame a la clínica."
)

#: ADR-18: several patients share this handset. Asks rather than guesses, and
#: names nobody for the same reason as above.
SHARED_HANDSET: Final = (
    "Este número está registrado para más de una persona. "
    "Para continuar, por favor llame a la clínica e indique a nombre de quién "
    "es la cita."
)

#: ADR-19: no valid consent for this purpose. Does not re-ask for consent over
#: the channel the consent would authorise -- that circularity is why consent
#: is captured at reception (CLAUDE.md §9a).
NO_CONSENT: Final = (
    "Para poder escribirle por este medio necesitamos su autorización. "
    "Por favor acérquese a la clínica o llámenos para registrarla."
)

OPTED_OUT: Final = (
    "Hemos registrado que no desea recibir más mensajes por este medio. "
    "Si cambia de opinión, por favor llame a la clínica."
)

NO_SLOTS: Final = (
    "No encontramos horarios disponibles con los criterios indicados. "
    "Un miembro del personal de la clínica se pondrá en contacto con usted."
)

#: Both groups of dates turned down. The words are the client's (24 December 2026). The
#: appointment stays as it was, and a case is opened so staff see who wanted another date.
NO_MORE_OFFERS: Final = (
    "Señor(a) {name}, por el momento no tenemos más fechas disponibles. "
    "Por favor comuníquese con la clínica al {clinic_phone}."
)

#: Said when a patient confirms or cancels something that is not there. Not an
#: error message: a patient tapping a stale button has done nothing wrong.
NO_APPOINTMENT: Final = (
    "No encontramos una cita activa asociada a este número. "
    "Si cree que es un error, por favor llame a la clínica."
)


#: Which templates carry appointment facts, and therefore what the provenance
#: stage will require of them. A template absent from here carries none, and
#: `MessageKind.FALLBACK` requires nothing — that is what lets the exhaustion
#: path pass the gate from any state.
KINDS: Final[dict[str, MessageKind]] = {
    CONFIRMED: MessageKind.CONFIRMATION,
    CANCELLED: MessageKind.CANCELLATION,
    RESCHEDULED: MessageKind.CONFIRMATION,
    FIRST_MESSAGE: MessageKind.REMINDER,
    REMINDER: MessageKind.REMINDER,
    SMS_REMINDER: MessageKind.REMINDER,
    EMAIL_REMINDER: MessageKind.REMINDER,
    EMAIL_VIDEO_PATIENT: MessageKind.VIDEO_LINK,
    EMAIL_VIDEO_DOCTOR: MessageKind.VIDEO_LINK,
    OFFER_INTRO: MessageKind.SLOT_OFFER,
}


class MissingFact(Exception):
    """A template needed a fact that `verified_facts` does not hold.

    Raised rather than rendered, because a message reading "su cita el �"
    is worse than no message: the patient cannot act on it and may believe the
    appointment is confirmed.
    """


def _values(facts: VerifiedFacts) -> dict[str, str]:
    """Every value a template may use, from verified facts; `MISSING` where one is absent."""
    slot = facts.all_times()[0] if facts.all_times() else None
    address = facts.location_address.rstrip(". ") if facts.location_address else ""
    phone = f"Teléfono: {facts.clinic_phone}" if facts.clinic_phone else ""
    place = ". ".join(part for part in (address, phone) if part)
    return {
        "date": slot.date_text if slot else MISSING,
        "time": slot.time_text if slot else MISSING,
        "first_date": facts.offered_slots[0].date_text if facts.offered_slots else MISSING,
        "doctor": facts.doctor_name or MISSING,
        "specialty": facts.specialty or MISSING,
        "location": facts.location_name or MISSING,
        "clinic": facts.clinic_name or MISSING,
        "clinic_phone": facts.clinic_phone or MISSING,
        "name": facts.patient_given_name or MISSING,
        "video_link": facts.video_link or MISSING,
        "arrive": (
            str(facts.arrive_minutes_early) if facts.arrive_minutes_early is not None else MISSING
        ),
        # A site with no recorded address still gets its message: Meta rejects an empty
        # variable, and a message withheld for this would leave the patient with nothing.
        "address": address or "consulte con la clínica",
        # Optional: empty when the clinic has not configured them, and never
        # reported as missing.
        "place_line": f"\n\n{place}" if place else "",
        "address_line": f" Dirección: {address}." if address else "",
        "note_line": f" {facts.clinic_note}" if facts.clinic_note else "",
    }


def render(template: str, facts: VerifiedFacts) -> str:
    """Fill a template from verified facts only.

    The variable names here are the whole vocabulary a template may use. There
    is no path from a template to a value a tool did not establish, which is
    how templated text gets the provenance guarantee without a model in its
    way.
    """
    values = _values(facts)
    # "8:00 a.m." already ends in a period, so a template that closes its sentence after
    # `{time}` would print "a.m..". One rule here instead of a care in every template.
    text = template.format(**values).replace("a.m..", "a.m.").replace("p.m..", "p.m.")
    if MISSING in text:
        missing = [
            key for key, value in values.items() if value == MISSING and f"{{{key}}}" in template
        ]
        raise MissingFact(f"template needs facts that are not verified: {', '.join(missing)}")
    return text


def _fields(template: str) -> list[str]:
    return [name for _, name, _, _ in string.Formatter().parse(template) if name]


def meta_body(template: str) -> str:
    """The template as Meta wants it submitted: each `{field}` as a numbered `{{n}}`.

    What goes to approval is this body, so the wording the client approves, the wording
    Meta approves and the wording the dispatcher fills are one string.
    """
    out = template
    for number, name in enumerate(_fields(template), start=1):
        out = out.replace("{" + name + "}", "{{" + str(number) + "}}", 1)
    return out


def meta_params(template: str, facts: VerifiedFacts) -> tuple[str, ...]:
    """The values for `meta_body`, in order, resolved from verified facts only.

    Raises `MissingFact` for a fact that is not there, exactly as `render` does, so a
    template message can no more carry a value no tool established than a reply can.
    Meta forbids a line break or a run of spaces inside a parameter, so each is passed on one
    line with single spaces.
    """
    rendered = _values(facts)
    missing = [name for name in _fields(template) if rendered.get(name) == MISSING]
    if missing:
        raise MissingFact(f"template needs facts that are not verified: {', '.join(missing)}")
    return tuple(" ".join(rendered[name].split()) for name in _fields(template))


def render_offer(facts: VerifiedFacts) -> str:
    """The list of dates, numbered so a reply of "2" is unambiguous: the dates, each with its
    time and doctor, then "other dates" and "cancel" on the next numbers (only "cancel" in
    the last group).

    Numbered rather than relying on the patient retyping a date: a reply of
    "2" is a choice this code can resolve against the offer it sent, while
    "el martes" is text that would have to be interpreted.
    """
    if not facts.offered_slots:
        raise MissingFact("an offer with no slots is not an offer")
    lines = [render(OFFER_WARNING, facts), ""] if facts.offer_repeated else []
    lines += [render(OFFER_MORE_INTRO if facts.last_offer else OFFER_INTRO, facts), ""]
    options = [
        ", ".join(filter(None, (slot.date_text, slot.time_text, slot.doctor_name)))
        for slot in facts.offered_slots
    ]
    dates = len(options)
    options += [OFFER_CANCEL] if facts.last_offer else [OFFER_OTHER_DATES, OFFER_CANCEL]
    numbered = [f"{number}. {option}" for number, option in enumerate(options, start=1)]
    return "\n".join([*lines, *numbered[:dates], "", *numbered[dates:]])
