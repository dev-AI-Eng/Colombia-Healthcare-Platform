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
from src.conversation.validator import MessageKind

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

#: Offered times are appended by `render_offer`, because the count varies.
OFFER_INTRO: Final = "Estos son los horarios disponibles con {doctor}:"

#: The two numbered choices that follow the dates (the client's request of 29
#: November), so a patient answers with one number and types no word. They
#: take the next two numbers after the last date, wherever that is: 6 and 7
#: after five dates. `classify.offer_option` reads the reply against exactly
#: this numbering.
OFFER_OTHER_DATES: Final = "Quiero otras fechas"
#: In the last group there is no third one to ask for, so the first option
#: says what choosing it does instead of promising dates that are not there.
OFFER_NONE_FIT: Final = "Ninguna de estas fechas"
OFFER_CANCEL: Final = "Cancelar la cita"

OFFER_FOOTER: Final = "Responda con el número de la opción que prefiera."

#: The client's closing message once both rounds of dates are turned down. It says the
#: current appointment stays (9 December): "no more appointments available" alone reads as if
#: it had been cancelled.
NO_MORE_OFFERS: Final = (
    "No hay más citas disponibles por este medio. "
    "Su cita actual se mantiene el {date} a las {time}. "
    "Si desea una cita, por favor comuníquese con la clínica."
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

#: The reminder, written from the client's reference of 9 December. Three numbered answers,
#: read against the last message we sent (`classify.reminder_option`), so a tap on a button
#: and a typed digit are the same reply. `{note_line}` carries the clinic's own sentence
#: ("bring your exams"); the options are the same in both versions.
REMINDER_OPTIONS: Final = (
    "Responda con el número de su opción:\n"
    "1 - Confirmo mi asistencia.\n"
    "2 - No podré asistir.\n"
    "3 - Deseo reprogramar mi cita."
)

REMINDER: Final = (
    "Señor(a) {name}, le saluda el asistente virtual de {clinic}. "
    "Tiene una cita con estos detalles: Especialidad: {specialty}. Médico(a): {doctor}. "
    "Fecha: {date}. Hora: {time}. Recuerde llegar {arrive} minutos antes.{note_line}\n"
    + REMINDER_OPTIONS
)

#: The same reminder without the patient's name, the specialty or the doctor. The client's
#: counsel has not yet said whether those may travel by WhatsApp (they can reveal a
#: condition), so this is the default; a clinic opts into the full text with the
#: `reminder_detail` setting once the answer is yes.
REMINDER_MINIMAL: Final = (
    "Le saluda el asistente virtual de {clinic}. Tiene una cita el {date} a las {time}. "
    "Recuerde llegar {arrive} minutos antes.{note_line}\n" + REMINDER_OPTIONS
)

REMINDER_DETAIL_SETTING: Final = "reminder_detail"

#: The no-reply fallback (M4): sent by SMS or email when the WhatsApp reminder had no answer.
#: Neither channel is read for replies, so it sends the patient back to WhatsApp or the
#: clinic's phone. Always the minimal detail, whatever the clinic's setting: a text message
#: or an inbox is read by whoever holds the phone or the account.
FALLBACK_REMINDER: Final = (
    "{clinic}: le recordamos su cita el {date} a las {time}. "
    "Para confirmarla o cambiarla, responda a nuestro mensaje de WhatsApp "
    "o llame a la clínica al {clinic_phone}."
)

#: The emergency-contact notice (M4). Nothing about the patient, the appointment or their
#: health: only who is writing and a number to call. Sent only where the patient's
#: authorization covers it.
EMERGENCY_CONTACT_NOTICE: Final = (
    "Le escribimos de {clinic}. Por favor comuníquese con la clínica al {clinic_phone}."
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
    REMINDER: MessageKind.REMINDER,
    REMINDER_MINIMAL: MessageKind.REMINDER,
    FALLBACK_REMINDER: MessageKind.REMINDER,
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
    return {
        "date": slot.date_text if slot else MISSING,
        "time": slot.time_text if slot else MISSING,
        "doctor": facts.doctor_name or MISSING,
        "specialty": facts.specialty or MISSING,
        "location": facts.location_name or MISSING,
        "clinic": facts.clinic_name or MISSING,
        "clinic_phone": facts.clinic_phone or MISSING,
        "name": facts.patient_given_name or MISSING,
        "arrive": (
            str(facts.arrive_minutes_early) if facts.arrive_minutes_early is not None else MISSING
        ),
        # Optional: empty when the clinic has not configured them, and never
        # reported as missing.
        "address_line": (
            f" Dirección: {facts.location_address.rstrip('. ')}." if facts.location_address else ""
        ),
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
    Meta forbids a line break or a run of spaces inside a parameter, so the clinic's note
    (which starts with a space in the rendered text) is passed trimmed.
    """
    rendered = {name: value for name, value in _values(facts).items()}
    missing = [name for name in _fields(template) if rendered.get(name) == MISSING]
    if missing:
        raise MissingFact(f"template needs facts that are not verified: {', '.join(missing)}")
    return tuple(" ".join(str(rendered[name]).split()) for name in _fields(template))


def render_reminder(facts: VerifiedFacts, *, detail: str = "minimal") -> str:
    """The reminder at the detail the clinic allows: "full" or, by default, "minimal"."""
    return render(REMINDER if detail == "full" else REMINDER_MINIMAL, facts)


def render_offer(facts: VerifiedFacts) -> str:
    """The slot offer, numbered so a reply of "2" is unambiguous: the dates,
    then "other dates" and "cancel" as the next two numbers.

    Numbered rather than relying on the patient retyping a date: a reply of
    "2" is a choice this code can resolve against the offer it sent, while
    "el martes" is text that would have to be interpreted.
    """
    if not facts.offered_slots:
        raise MissingFact("an offer with no slots is not an offer")
    lines = [render(OFFER_INTRO, facts)]
    lines.extend(
        f"{index}. {slot.date_text} a las {slot.time_text}"
        for index, slot in enumerate(facts.offered_slots, start=1)
    )
    dates = len(facts.offered_slots)
    lines.append(f"{dates + 1}. {OFFER_NONE_FIT if facts.last_offer else OFFER_OTHER_DATES}")
    lines.append(f"{dates + 2}. {OFFER_CANCEL}")
    lines.append(OFFER_FOOTER)
    return "\n".join(lines)
