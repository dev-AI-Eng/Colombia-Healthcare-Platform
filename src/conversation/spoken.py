"""The spoken form of an approved message, for voice replies (M4, Part 2).

The text a patient hears is the text a patient reads, with only the written
conventions rewritten as words: "8:00 a.m." becomes "ocho de la mañana", "1." at
the start of a line becomes "Opción uno". That is the whole job, and it is why a
voice reply can be sent without a second pass through the safety gate: this
function can change digits into words and drop a title, and it can add nothing
that is not already in the approved text (rule 4). `tests/unit/test_conversation_spoken.py`
asserts that no word is added beyond a closed list of connectives.

Spanish for Colombia: "primero de diciembre" for the 1st, cardinals for the
rest, "a la una" for one o'clock, and the day periods Colombians use.
"""

from __future__ import annotations

import re
from typing import Final

_UNITS: Final = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
    "diez",
    "once",
    "doce",
    "trece",
    "catorce",
    "quince",
    "dieciséis",
    "diecisiete",
    "dieciocho",
    "diecinueve",
    "veinte",
    "veintiuno",
    "veintidós",
    "veintitrés",
    "veinticuatro",
    "veinticinco",
    "veintiséis",
    "veintisiete",
    "veintiocho",
    "veintinueve",
]
_TENS: Final = {
    3: "treinta",
    4: "cuarenta",
    5: "cincuenta",
    6: "sesenta",
    7: "setenta",
    8: "ochenta",
    9: "noventa",
}
_HUNDREDS: Final = {
    2: "doscientos",
    3: "trescientos",
    4: "cuatrocientos",
    5: "quinientos",
    6: "seiscientos",
    7: "setecientos",
    8: "ochocientos",
    9: "novecientos",
}
_DIGIT_WORD: Final = [
    "cero",
    "uno",
    "dos",
    "tres",
    "cuatro",
    "cinco",
    "seis",
    "siete",
    "ocho",
    "nueve",
]


def number_words(n: int) -> str:
    """A cardinal from 0 to 999 in Spanish."""
    if not 0 <= n <= 999:
        raise ValueError("number_words handles 0 to 999")
    if n < 30:
        return _UNITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        return _TENS[tens] if unit == 0 else f"{_TENS[tens]} y {_UNITS[unit]}"
    if n == 100:
        return "cien"
    hundreds, rest = divmod(n, 100)
    head = "ciento" if hundreds == 1 else _HUNDREDS[hundreds]
    return head if rest == 0 else f"{head} {number_words(rest)}"


def _digits(text: str) -> str:
    return " ".join(_DIGIT_WORD[int(ch)] for ch in text)


def _clock(hour: int, minute: int, meridiem: str) -> tuple[str, str]:
    """(the article, the time in words) for a 12-hour clock time."""
    if meridiem == "a":
        period = "de la mañana" if 6 <= hour <= 11 else "de la madrugada"
    elif hour == 12:
        period = "del mediodía"
    else:
        period = "de la tarde" if hour <= 6 else "de la noche"
    hours = "una" if hour == 1 else number_words(hour)
    words = hours if minute == 0 else f"{hours} y {number_words(minute)}"
    return ("a la" if hour == 1 else "a las"), f"{words} {period}"


_TIME = re.compile(r"(a las )?(\d{1,2}):(\d{2}) ?([ap])\. ?m\.", re.IGNORECASE)
_DATE = re.compile(
    r"\b(\d{1,2}) de (enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|"
    r"octubre|noviembre|diciembre)\b"
)
_OPTION = re.compile(r"^(\d{1,2})\. ", re.MULTILINE)
_NUMBER = re.compile(r"\d+")
#: "+57 601 555 0101": a country code, then groups. Read the code as a number and
#: every other group digit by digit, which is how a person dictates a phone.
_PHONE = re.compile(r"\+(\d{1,3})((?: \d{2,4}){2,})")


def _time(match: re.Match[str]) -> str:
    article, words = _clock(int(match.group(2)), int(match.group(3)), match.group(4).lower())
    return f"{article} {words}" if match.group(1) else words


def _date(match: re.Match[str]) -> str:
    day = int(match.group(1))
    return f"{'primero' if day == 1 else number_words(day)} de {match.group(2)}"


def _number(match: re.Match[str]) -> str:
    text = match.group(0)
    return number_words(int(text)) if len(text) <= 3 and not text.startswith("0") else _digits(text)


def _phone(match: re.Match[str]) -> str:
    groups = ", ".join(_digits(group) for group in match.group(2).split())
    return f"más {number_words(int(match.group(1)))}, {groups}"


def to_spoken(text: str) -> str:
    """Rewrite approved text so a speech engine reads it as a person would."""
    out = _PHONE.sub(_phone, text)
    out = _TIME.sub(_time, out)
    out = _DATE.sub(_date, out)
    out = _OPTION.sub(lambda m: f"Opción {number_words(int(m.group(1)))}: ", out)
    out = out.replace("Dr(a). ", "")
    out = out.replace("#", "número")
    out = _NUMBER.sub(_number, out)
    out = re.sub(r"(?<=[a-záéíóúñ])-(?=[a-záéíóúñ])", " ", out)
    return re.sub(r"[ \t]+", " ", out).strip()
