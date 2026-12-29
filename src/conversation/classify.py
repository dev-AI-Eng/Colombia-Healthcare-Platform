"""Patient text to one intent from a closed set (rule 3).

This is the only place a patient's words are read, and the only thing it may
produce is an `Intent`. The text selects no patient, no appointment and no
tool — `identify` resolved those from the sender's blind index before this runs.

**Deterministic, not a model.** M3's intents are six keyword-shaped decisions
on short replies: "SI", "confirmo", "cancelar", "otra fecha", "2". A model adds
a provider call, a cost and a failure mode to a decision that a lexicon answers
more reliably, and the one case a model would handle better — genuinely
ambiguous prose — is the case that must go to a human anyway.

**`unclear` is a real answer, not a fallback.** Anything this cannot place
becomes `UNCLEAR`, which routes to a templated reply offering the clinic's
number. Guessing between "cancel" and "reschedule" on an unclear message is how
a patient loses an appointment they meant to move.

**Clinical content outranks everything.** A message that mentions symptoms is
`CLINICAL` even if it also says "confirmo", because rule 5 routes anything
clinical to a human and a confirmation is not worth missing that.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Final

from src.conversation.facts import normalise
from src.conversation.state import Intent
from src.scheduling.models import Menu

#: Checked first and wins outright: rule 5. Symptom and medication words, not
#: an attempt at diagnosis — the question is only "is this clinical", and a
#: human answers it from here.
_CLINICAL: Final[tuple[str, ...]] = (
    r"\bdolor(es)?\b",
    r"\bme duele\b",
    r"\bfiebre\b",
    r"\bsangr(a|ado|e)\b",
    r"\bmareo?s?\b",
    r"\bvomit(o|os|ando)\b",
    r"\bdiarrea\b",
    r"\bsintomas?\b",
    r"\bgrave\b",
    r"\bemergencia\b",
    r"\burgencia\b",
    r"\bmedicamento\b",
    r"\bpastilla\b",
    r"\breceta\b",
    r"\bdosis\b",
    r"\bresultado?s?\b",
    r"\bexamen(es)?\b.{0,20}\b(sali(o|eron)|dice|significa)\b",
    r"\bque tengo\b",
    r"\bes normal\b",
    r"\bestoy (mal|peor|preocupad)",
    r"\bno puedo (respirar|caminar|moverme)\b",
    r"\bembarazada\b",
    r"\balergi(a|co)\b",
)

#: Asking for a person. Checked before the action words, because "quiero
#: hablar con alguien para cancelar" wants a person, not a cancellation.
_HUMAN: Final[tuple[str, ...]] = (
    r"\bhablar con (alguien|una persona|un humano|la clinica|recepcion)\b",
    r"\bcomunicar(me|se)\b",
    r"\batencion (personal|humana)\b",
    r"\bllamenme\b",
    r"\bque me llamen\b",
    r"\bno entiendo\b.{0,30}\b(ayuda|persona)\b",
    r"\bagente\b",
)

#: Opting out of the channel. Must be honoured whatever else the message says.
_OPT_OUT: Final[tuple[str, ...]] = (
    r"\bno (quiero|deseo) (mas )?(mensajes|recibir)\b",
    r"\bdar de baja\b",
    r"\bbaja\b",
    r"\bdeten(er|ga)\b.{0,15}\bmensajes\b",
    r"^stop$",
    r"\bno me escriban\b",
    r"\bno escriban mas\b",
)

_CANCEL: Final[tuple[str, ...]] = (
    r"\bcancel(ar|o|en|e|a|ada|ado)\b",
    r"\banul(ar|o|e|a)\b",
    r"\bno (voy|podre|puedo) (a )?(ir|asistir)\b",
    r"\bno asistir(e)?\b",
    r"\bya no\b.{0,15}\bcita\b",
    r"^no$",
)

_RESCHEDULE: Final[tuple[str, ...]] = (
    r"\breprogram(ar|e|en)\b",
    r"\bcambiar\b.{0,20}\b(cita|fecha|hora|dia)\b",
    r"\botras? (fechas?|horas?|citas?|dias?)\b",
    r"\botros? (dias?|horarios?)\b",
    r"\bmover\b.{0,15}\bcita\b",
    r"\bmas tarde\b",
    r"\bmas temprano\b",
    r"\bno me (sirve|queda bien|funciona)\b",
    r"\bpuede ser (otro|otra)\b",
    r"\bdisponib(le|ilidad)\b",
)

_CONFIRM: Final[tuple[str, ...]] = (
    r"\bconfirm(ar|o|ado|ada|e)\b",
    r"\bsi,? (asisto|voy|confirmo)\b",
    r"\bclaro que si\b",
    r"\bahi (estare|voy)\b",
    r"\bde acuerdo\b",
    r"\bperfecto\b",
    r"\bok(ay)?\b",
    r"\bentendido\b",
    r"\bvoy a (ir|asistir)\b",
    r"^si$",
    r"^s$",
    r"^1$",
)


def _matches(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def classify_intent(inbound: str) -> Intent:
    """One intent from a closed set.

    Order is the design. Clinical first (rule 5), then a request for a person,
    then opting out, then the three scheduling actions. Cancel is checked
    before confirm so "no voy a confirmar" is a cancellation rather than a
    confirmation, and reschedule before confirm so "ok pero otra fecha" moves
    the appointment rather than confirming the one the patient just rejected.
    """
    text = normalise(inbound)
    if not text:
        return Intent.UNCLEAR

    if _matches(text, _CLINICAL):
        return Intent.CLINICAL
    if _matches(text, _HUMAN):
        return Intent.HUMAN
    if _matches(text, _OPT_OUT):
        return Intent.OPT_OUT
    if _matches(text, _RESCHEDULE):
        return Intent.RESCHEDULE
    if _matches(text, _CANCEL):
        return Intent.CANCEL
    if _matches(text, _CONFIRM):
        return Intent.CONFIRM
    return Intent.UNCLEAR


#: Turning down every offered date. Only consulted while an offer is open,
#: which is what makes a bare "no" safe to read this way: in answer to "which
#: of these dates?", "no" means none of them, not "cancel my appointment".
_DECLINES_OFFER: Final[tuple[str, ...]] = (
    r"^no[.!]*$",
    # "ningún" before a masculine noun ("ningún horario"), as well as
    # "ninguno" and "ninguna".
    r"\bningun[oa]?s?\b",
    r"\botras? (fechas?|opciones|horas|dias)\b",
    r"\botros? horarios?\b",
    # "más fechas", "mas opciones": how a patient asks in writing for more dates, the one
    # reply the client wants answered with the closing message in the last group.
    r"\bmas (fechas?|opciones|horarios?|citas?)\b",
    r"\bno me (sirve|sirven|queda|quedan)\b",
)


def declines_offer(inbound: str) -> bool:
    """Whether a reply to an offer turns down every date in it."""
    return _matches(normalise(inbound), _DECLINES_OFFER)


class OfferOption(StrEnum):
    """What a number after the dates in an offer means (`templates.render_offer`)."""

    OTHER_DATES = "other_dates"
    CANCEL = "cancel"


#: A number written as a word or as an ordinal, the forms a patient uses as often
#: as the digit. `una` is left out on purpose: it is the article ("una cita") and
#: the hour ("la una"), and no offer is long enough to need an "una" option.
_NUMBER_WORDS: Final[dict[str, int]] = {
    **{
        word: value
        for value, word in enumerate(
            ("uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez"),
            start=1,
        )
    },
    **{
        word: value
        for value, words in enumerate(
            (
                ("primero", "primera"),
                ("segundo", "segunda"),
                ("tercero", "tercera"),
                ("cuarto", "cuarta"),
                ("quinto", "quinta"),
                ("sexto", "sexta"),
                ("septimo", "septima"),
                ("octavo", "octava"),
                ("noveno", "novena"),
                ("decimo", "decima"),
            ),
            start=1,
        )
        for word in words
    },
}
_NUMBER_WORD: Final = re.compile(
    r"\b(" + "|".join(sorted(_NUMBER_WORDS, key=len, reverse=True)) + r")\b"
)

#: The only words that may surround a number written in words and still leave the
#: reply a choice: "la segunda", "opcion tres", "quiero la cuarta, por favor".
#: Anything else ("a las tres", "dos horas antes", "la primera hora", "uno o dos")
#: is a sentence about something else, and a pick books an appointment.
_CHOICE_FILLER: Final = frozenset(
    {
        # what a patient says before the number
        "si",
        "ok",
        "vale",
        "listo",
        "quiero",
        "prefiero",
        "elijo",
        "escojo",
        "selecciono",
        "tomo",
        "me",
        "quedo",
        "con",
        "sirve",
        "queda",
        "dame",
        "deme",
        "seria",
        "es",
        # the words that name what is being chosen
        "la",
        "el",
        "lo",
        "opcion",
        "numero",
        "num",
        "fecha",
        "horario",
        "cita",
        "alternativa",
        # politeness
        "por",
        "favor",
        "porfa",
        "gracias",
    }
)
_GREETING: Final = re.compile(r"^(hola|buenas|buenos dias|buenas tardes|buenas noches)\b[ ,.!]*")


def _only_filler_around(text: str, word: str) -> bool:
    words = _GREETING.sub("", re.sub(r"[^\w\s]", " ", text)).split()
    words.remove(word)
    return all(other in _CHOICE_FILLER for other in words)


def _option_number(inbound: str) -> int | None:
    """The one option number a reply names, in digits or in words, or None.

    **One clear number, or nothing.** Booking is the one action here that moves a
    patient's appointment, so a reply that could mean two things is not read as
    either. Reading the first number in "el 2 no" or "ni el 2 ni el 3" booked the
    very date the patient had just refused, and "1 hora antes" booked option 1.
    Anything with a negation, with more than one number, or with a number that is
    a quantity, a time or a date is not a choice; the patient is asked again and
    answers with the number alone.

    A digit is read from any sentence that names exactly one. A number in words is
    stricter, because the words are also ordinary Spanish: it counts only when
    nothing but filler surrounds it (`_CHOICE_FILLER`).
    """
    text = normalise(inbound)
    if _NOT_A_PICK.search(text):
        return None
    digits = {int(n) for n in re.findall(r"(?<![\w-])(\d{1,2})(?!\w)", text)}
    words = _NUMBER_WORD.findall(text)
    if len(digits) + len(words) != 1:
        return None
    if digits:
        return digits.pop()
    return _NUMBER_WORDS[words[0]] if _only_filler_around(text, words[0]) else None


def chosen_slot(inbound: str, offered: int) -> int | None:
    """Which numbered date the patient picked, or None.

    An offer is numbered (`templates.render_offer`) precisely so this is a
    resolvable choice rather than a sentence to interpret: "2", "la segunda" and
    "opcion dos" resolve against the offer we sent, while "el martes" would not
    when two Tuesdays were offered.
    """
    if offered <= 0:
        return None
    index = _option_number(inbound)
    return index if index is not None and 1 <= index <= offered else None


_ECHO_LABELS: Final = {
    "confirmo mi asistencia": 1,
    "no podre asistir": 2,
    "cancelo mi cita": 2,
    "deseo reprogramar mi cita": 3,
}
_MENU_ECHO: Final = re.compile(
    r"^\s*([123])\s*[-.):]\s*(" + "|".join(_ECHO_LABELS) + r")\s*\.?\s*$"
)


_ASKED_NO: Final = re.compile(
    r"\bno\b|\bmantener\b|\bmantengo\b|\bmantenga\b|\bconservar\b|\bdejar\b"
)
_ASKED_YES: Final = re.compile(
    r"\bsi\b|\bclaro\b|\bcancelar\b|\bcancela\b|\bcancelo\b|\badelante\b"
)
_NO_CANCEL: Final = re.compile(r"\bno\b\s+(?:\w+\s+){0,2}cancel")


def cancel_answer(inbound: str) -> bool | None:
    """The patient's answer to "do you want to cancel?": True to cancel, False to keep, or None.

    Only called while that question is open, which is why a bare "1" means yes and "2" no: they
    are read against the question, ahead of any other meaning those digits have. Anything that
    could mean both ("si, no") or neither answers nothing, and nothing is cancelled.
    """
    text = normalise(inbound)
    number = _option_number(text)
    if number in (1, 2):
        return number == 1
    if number is not None or re.search(r"\d", text):
        # A digit that is not one clear 1 or 2 ("3", "no la 1", "1 y 2") answers nothing.
        return None
    if _NO_CANCEL.search(text):
        return False
    yes, no = bool(_ASKED_YES.search(text)), bool(_ASKED_NO.search(text))
    if yes == no:
        return None
    return yes


#: What each number means under the two messages the clinic sends (`templates.FIRST_MESSAGE`,
#: `templates.REMINDER`). The list of dates has its own reading (`offer_option`).
_MENU_OPTIONS: Final[dict[Menu, dict[int, Intent]]] = {
    Menu.FIRST: {1: Intent.CONFIRM, 2: Intent.CANCEL, 3: Intent.RESCHEDULE},
    Menu.REMINDER: {1: Intent.CONFIRM, 2: Intent.CANCEL},
}


def menu_option(inbound: str, menu: Menu) -> Intent | None:
    """The answer to the numbered options of the last message we sent, or None.

    Only called with the menu that message carried, so a bare "2" can mean "cannot attend"
    (with a list of dates open the same digit is a date, which is why the graph decides which
    reading applies). The same clear-number rule as every pick: "2 y 3", "no la 2" and
    "a las 2" answer nothing.
    """
    options = _MENU_OPTIONS.get(menu, {})
    # A patient who types back the whole line ("2 - No podré asistir") is answering clearly,
    # but its own words would trip the negation rule. Accepted only when the number and the
    # label are the pair we printed.
    echoed = _MENU_ECHO.match(normalise(inbound))
    if echoed is not None:
        number = int(echoed.group(1))
        return options.get(number) if _ECHO_LABELS[echoed.group(2)] == number else None
    return options.get(_option_number(inbound) or 0)


def answers_menu(inbound: str, menu: Menu, intent: Intent) -> bool:
    """Whether clear words ("confirmo", "cancelar") name an option that menu carries.

    A reply with a number in it answers by its number or not at all: "1 y 2" is not an answer
    however its words read.
    """
    return intent in _MENU_OPTIONS.get(menu, {}).values() and not re.search(r"\d", inbound)


def offer_option(inbound: str, shown: int, *, last: bool = False) -> OfferOption | None:
    """Whether the reply picked "other dates" or "cancel", the two numbers that
    follow the `shown` dates of an offer, or neither.

    Numbered after the last date, wherever that is: 6 and 7 after five dates, 4
    and 5 after three. The last group has only "cancel", on the number after its
    dates. The same clear-number rule as a pick, so "no la 6" and "6 y 7" are neither.
    """
    if shown <= 0:
        return None
    number = _option_number(inbound)
    options = (OfferOption.CANCEL,) if last else (OfferOption.OTHER_DATES, OfferOption.CANCEL)
    position = (number or 0) - shown
    return options[position - 1] if 1 <= position <= len(options) else None


#: Words that are about an appointment whatever was said before them. "Perfecto", "no" and "otro
#: día" are not here: on their own they may answer a question about how somebody feels.
_NAMES_APPOINTMENT: Final[tuple[str, ...]] = (
    r"\bcitas?\b",
    r"\bconfirm\w*\b",
    r"\bcancel\w*\b",
    r"\breprogram\w*\b",
    r"\basist(o|ir|ire)\b",
)


def answers_appointment(inbound: str) -> bool:
    """Whether this could answer a message about an appointment that has just been sent."""
    return (
        classify_intent(inbound) in {Intent.CONFIRM, Intent.CANCEL, Intent.RESCHEDULE}
        or declines_offer(inbound)
        or _option_number(inbound) is not None
    )


def names_appointment(inbound: str) -> bool:
    """Whether this is about an appointment even when nothing was asked: it says so, or it is
    one of the numbers that only an appointment message carries."""
    return _matches(normalise(inbound), _NAMES_APPOINTMENT) or _option_number(inbound) is not None


#: What makes a reply containing a number something other than a choice: a
#: negation (the patient may be refusing that very date), a minus sign, a
#: clock time, a quantity of time, or a date.
_NOT_A_PICK: Final = re.compile(
    r"\b(no|ni|tampoco|nunca|jamas|nada)\b"
    r"|-\s*\d"
    r"|\blas\s+\d"
    r"|\d:\d"
    r"|\d+\s*(horas?|hrs?|minutos?|mins?|dias?|semanas?|meses|mes|am|pm|a\.m\.?|p\.m\.?)\b"
    r"|\d+\s+de\s+(enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\b"
)
