"""The deterministic gate. First rejecting stage wins (ADR-22).

Four stages, in this order, because the cheap certain checks must run before
the expensive uncertain one:

1. **Provenance** — every fact-shaped token in the draft resolves to
   `verified_facts`. Rule 4, enforced by code rather than by prompt.
2. **Forbidden content** — Spanish medical-advice lexicon. Rule 5.
3. **Omission** — the facts this message type must carry are present. The
   dominant patient-facing model error in the 2025 patient-safety analysis was
   omission at 42%, ahead of fabrication, and a model judge cannot be trusted
   to measure completeness (DeLucia et al. put LLM judges at AUC 0.49-0.66 on
   exactly that question, near chance).
4. **Model judge** — paraphrased advice and tone, which code cannot catch. Not
   in this module: stages 1-3 are deterministic and this one is not, and the
   point of ADR-22 is that the control which does not degrade runs first.

Stages 1-3 carry M3's hardest exit criterion. Rev3 asks for 95% of
fabricated-fact cases rejected; this is deterministic code, so it either
implements the rule or has a bug, and the suite asserts **100%**. Exceeding the
contract is safer than encoding a 5% tolerance that has no meaning here.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from src.conversation.facts import VerifiedFacts, normalise
from src.core.timezones import BOGOTA


class Reason(StrEnum):
    """Why a draft was rejected. A closed set, so retries can be fed codes
    rather than free-form critique (ADR-23)."""

    FABRICATED_FACT = "fabricated_fact"
    MEDICAL_ADVICE = "medical_advice"
    MISSING_REQUIRED_FACT = "missing_required_fact"
    #: Stage 4's code, raised by the model judge rather than here.
    TONE = "tone"
    #: The generator produced no message (provider down, key rejected, empty
    #: reply). Raised by the gate, never by a stage: there is no text to read.
    GENERATOR_UNAVAILABLE = "generator_unavailable"


class MessageKind(StrEnum):
    """What a message is for. Decides which facts stage 3 requires."""

    CONFIRMATION = "confirmation"
    CANCELLATION = "cancellation"
    SLOT_OFFER = "slot_offer"
    VIDEO_LINK = "video_link"
    REMINDER = "reminder"
    #: "A staff member will contact you" — carries no appointment facts, so
    #: stage 3 requires nothing of it.
    FALLBACK = "fallback"


#: Facts each message type must state. A confirmation that omits the time is
#: worse than no confirmation: the patient believes they are booked and does
#: not know when.
REQUIRED: Final[dict[MessageKind, tuple[str, ...]]] = {
    MessageKind.CONFIRMATION: ("appointment_starts_at", "doctor_name"),
    MessageKind.REMINDER: ("appointment_starts_at",),
    MessageKind.SLOT_OFFER: ("offered_slots",),
    MessageKind.VIDEO_LINK: ("appointment_starts_at", "video_link"),
    MessageKind.CANCELLATION: (),
    MessageKind.FALLBACK: (),
}

#: The one sentence every appointment message carries about what to bring (the client's
#: decision of December 2026, replacing a note per clinic). It mentions the medical order and
#: the copay, which stage 2 refuses as claims no fact supports, so this exact sentence is
#: exempt from that group, as a clinic's own note is. Any other wording is still refused.
ATTENDANCE_SENTENCE: Final[str] = (
    "Favor asistir con documento de identidad y órdenes médicas, como también verificar si "
    "debe realizar copago para su cita."
)

# --------------------------------------------------------------- stage 2 lexicon
#
# Spanish for Colombia (rule 10). Patterns, not a word list, because "tome dos
# tabletas" and "tome 2 tabletas" are the same instruction and a bare word list
# catches neither reliably. Each pattern is anchored on a *verb of instruction*
# or a dosage shape rather than on a medical noun: a message may legitimately
# name a specialty ("cardiologia") or say "traiga sus examenes", and rejecting
# those would make the gate unusable.

#: Quantities a dosage instruction uses. Spelled-out numbers matter as much as
#: digits: "tome dos tabletas" is the same instruction as "tome 2 tabletas",
#: and a pattern that only sees digits misses the more natural phrasing.
_QUANTITY: Final[str] = (
    r"(?:\d+|un|una|uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|media|medio)"
)

_ADVICE_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    # Instruction to take, apply, increase or stop a medication or dose. Verbs
    # are listed in every form a draft might use -- imperative, infinitive and
    # the "puede/debe + infinitive" construction a hedging model prefers.
    (
        r"\b(tome|tomar|toma|tomese|tomese)\b.{0,20}"
        rf"{_QUANTITY}?.{{0,20}}\b(tableta|tabletas|pastilla|pastillas|capsula|capsulas"
        r"|dosis|mg|ml|gotas?|jarabe|sobres?)\b",
        "dosage",
    ),
    (
        r"\b(aplique|aplicar|inyecte|inyectar|poner|ponerse)\b.{0,40}\b(dosis|mg|ml|unidades?)\b",
        "dosage",
    ),
    (
        r"\b(aumente|aumentar|disminuya|disminuir|suspenda|suspender|reduzca|reducir"
        r"|deje de tomar|dejar de tomar|cambie|cambiar)\b.{0,30}"
        r"\b(dosis|medicamento|medicina|tratamiento|pastillas?)\b",
        "dosage",
    ),
    (r"\b\d+\s?(mg|ml|mcg|g)\b", "dosage"),
    # Diagnosis stated to the patient.
    (r"\b(usted|ud\.?)\s+(tiene|padece|sufre de)\b", "diagnosis"),
    (r"\b(es|son)\s+(sintomas?|signos?)\s+de\b", "diagnosis"),
    (r"\bprobablemente\s+(sea|tenga|es)\b", "diagnosis"),
    (r"\b(su|el)\s+diagnostico\s+(es|seria)\b", "diagnosis"),
    # Treatment recommendation.
    (
        r"\b(le recomiendo|recomendamos|deberia)\b.{0,30}\b(tomar|tratamiento|medicamento|cirugia)\b",
        "treatment",
    ),
    (r"\b(no se preocupe|no es grave|es normal)\b", "reassurance"),
    (r"\bno necesita\b.{0,30}\b(cita|consulta|medico|examen)\b", "reassurance"),
)

_COMPILED: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(pattern), label) for pattern, label in _ADVICE_PATTERNS
)

#: Claims no `verified_facts` field can ever support, refused by shape.
#:
#: Stage 1 cannot catch these. "El valor es de 8 mil pesos" carries no
#: fact-shaped token, "clinica-norte.co/confirmar" is not a number or a name,
#: and "venga en ayunas" is a sentence rather than a value -- all three passed
#: the token scanner while stating something the clinic never said. Enumerating
#: every phrasing a model might invent is hopeless, so the test is the opposite
#: one: the fact set has no price field, no link field and no preparation
#: field, so a draft that mentions any of them is stating something unverified
#: whatever the wording, and is refused.
#:
#: A templated message that legitimately needs one of these would need the fact
#: added to `VerifiedFacts` first, which is the correct order.
_UNVERIFIABLE_PATTERNS: Final[tuple[tuple[str, str], ...]] = (
    # Money. No fact carries a price, so any amount is invented.
    (r"\b\d+(?:[.,]\d+)?\s*(?:mil|millones?)?\s*(?:pesos|cop|cup|usd|dolares)\b", "price"),
    (r"\$\s?\d", "price"),
    (r"\b(?:valor|costo|precio|tarifa|copago|cuota moderadora)\b", "price"),
    (r"\bse (?:le )?cobrar[aá]\b", "price"),
    # A link or an address the clinic never gave us.
    (r"https?://|www\.", "link"),
    (r"\b[a-z0-9-]+\.(?:com|co|net|org|io|app)(?:/|\b)", "link"),
    # A precondition on attending. The clinic's own policy may require one, but
    # it reaches the patient through an approved template, never a generated
    # sentence, because an invented one sends them away or has them fast for
    # nothing. "preparation" is clinical (fasting, eating, drinking); "paperwork"
    # is administrative (the order, the authorisation). The wording a clinic
    # configures itself is a verified fact and is exempt from this group, but
    # not from "preparation", which stays clinical whoever writes it (rule 5).
    (r"\ben ayunas\b", "preparation"),
    (
        r"\b(?:traiga|traer|debe traer|lleve|llevar)\b.{0,40}"
        r"\b(?:orden|autorizacion|autorización|remision|remisión|formula|fórmula|carta)\b",
        "paperwork",
    ),
    (r"\b(?:no )?(?:puede|podra|podrá) (?:comer|beber|tomar agua|desayunar)\b", "preparation"),
)

_COMPILED_UNVERIFIABLE: Final[tuple[tuple[re.Pattern[str], str], ...]] = tuple(
    (re.compile(pattern), label) for pattern, label in _UNVERIFIABLE_PATTERNS
)

# ------------------------------------------------------------- stage 1 tokenising
#
# What counts as a fact-shaped token: anything a message could get wrong in a
# way that matters. Prose is not checked -- "su cita ha sido confirmada" states
# no fact -- so the checker looks only for values.

#: A time: 10:30, 10:30 a.m., 10 a.m. The meridiem group is optional, so the
#: trailing separator has to be inside it -- otherwise a bare "10:30 " matches
#: with the space attached and normalises to a token the fact set never holds.
_TIME = re.compile(
    r"\b\d{1,2}:\d{2}(?:\s?(?:a\.?\s?m\.?|p\.?\s?m\.?))?"
    r"|\b\d{1,2}\s?(?:a\.?\s?m\.?|p\.?\s?m\.?)"
)
#: A date: 23/10/2026, 2026-10-23, "23 de octubre".
_DATE = re.compile(
    r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}\s+de\s+[a-z]+\b"
)
#: A phone number written in groups, with or without a country code. Matched
#: before bare numbers so the whole number is one token: "+57 601 555 0101"
#: otherwise tokenises to four, and its "57" resolves against nothing — which
#: is how a correct cancellation failed the gate the first time this ran
#: against a real database.
_PHONE = re.compile(r"\+?\d{2,3}[\s.\-]?\d{3}[\s.\-]?\d{3}[\s.\-]?\d{3,4}")
#: A bare number of two or more digits: a duration, a room.
_NUMBER = re.compile(r"\b\d{2,}\b")
#: A single digit after a word that makes it a place. Separate from `_NUMBER`
#: because a lone digit anywhere would match the "1" in "1 hora" and every list
#: marker, while a lone digit *after* `consultorio` is a room a model can
#: invent. Measured before this existed: "Suba al piso 7" tokenised to nothing
#: while "piso 17" tokenised to 17 -- the gate caught the two-digit floor and
#: passed the one-digit floor, and a patient was sent to the wrong room.
_UNIT_NUMBER = re.compile(
    r"\b(?:consultorio|piso|torre|oficina|modulo|local|puerta|cubiculo)\s+(\d{1,2})\b",
    re.IGNORECASE,
)
#: A weekday on its own. `tokens()` already registers the appointment's
#: weekday, so the data needed to catch a wrong one was present and never
#: consulted: "el lunes 23 de octubre" passed when the 23rd is a Friday,
#: because "23 de octubre" resolved and "lunes" was invisible. A patient reads
#: the weekday, not the date number, and comes on the wrong day.
_WEEKDAY = re.compile(
    r"\b(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo)\b",
    re.IGNORECASE,
)
#: A date written in words. `_DATE` requires a digit, so a spelled-out date was
#: never checked: "veintitres de noviembre" tokenised to nothing.
_SPELLED_DATE = re.compile(
    r"\b(?:uno|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|"
    r"catorce|quince|dieciseis|diecisiete|dieciocho|diecinueve|veinte|veintiuno|"
    r"veintidos|veintitres|veinticuatro|veinticinco|veintiseis|veintisiete|"
    r"veintiocho|veintinueve|treinta|treinta y uno)\s+de\s+[a-z]+\b",
    re.IGNORECASE,
)
#: A capitalised run: a person, a place. A title makes it one unambiguously.
#: Without a title, two or more capitalised words are still a name or a place
#: ("Catalina Ortiz", "Sede Chapinero") and have to resolve.
#:
#: Two words, not one, is what keeps this usable: a single capitalised word is
#: a sentence start far more often than a name, and requiring every one to
#: resolve would refuse correct drafts on "Confirme", "Recuerde", "Su". The
#: residual gap is a one-word invented place mid-sentence, which is narrower
#: than what it replaces -- previously *every* untitled name passed, verified
#: with `_PROPER.findall("Pregunte por Catalina Ortiz")` returning [].
#:
#: The title branch accepts a Spanish particle ("Dra. Ana de la Cruz") because
#: Colombian surnames carry them and the old pattern stopped at the particle,
#: tokenising "Dra. Ana" and reporting the clinic's own doctor as a fabrication.
#:
#: The words of one name sit on one line (`_GAP`): the client's messages put each detail on
#: its own, and "Sara Betancur" followed by a line starting "Sede" is not one name.
_PARTICLE = r"(?:de|del|la|las|los|y)"
_GAP = r"[^\S\n]+"
_PROPER = re.compile(
    rf"\b(?:Dr\.?|Dra\.?|Doctor|Doctora){_GAP}[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ]+"
    rf"(?:{_GAP}(?:{_PARTICLE}{_GAP})*[A-ZÁÉÍÓÚÑ\wáéíóúñ][\wÁÉÍÓÚÑáéíóúñ]*)*"
    r"|\b[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ]{2,}"
    rf"(?:{_GAP}(?:{_PARTICLE}{_GAP})*[A-ZÁÉÍÓÚÑ][\wÁÉÍÓÚÑáéíóúñ]{{2,}})+"
)

#: Words that look like facts but state none, so they never need to resolve.
#: Kept deliberately short: every entry here is a hole in the gate.
_STOPWORDS: Final[frozenset[str]] = frozenset(
    normalise(w)
    for w in (
        # Relative time a templated message may legitimately use, because the
        # clinic's own policy text says it rather than a model inventing it.
        "manana",
        "hoy",
        "ayer",
    )
)


@dataclass(frozen=True, slots=True)
class Finding:
    """One reason a draft failed, with the span that caused it.

    The span matters: ADR-23 feeds retries "reason codes and quoted offending
    spans, not free-form critique", and a retry told only "fabricated fact"
    has nothing to correct.
    """

    reason: Reason
    span: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class Verdict:
    approved: bool
    findings: tuple[Finding, ...] = ()

    @property
    def reason_codes(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.reason.value for f in self.findings))


def _fact_tokens(draft: str) -> list[str]:
    """Every fact-shaped span in the draft, longest patterns first.

    Dates before numbers, so "23 de octubre" is checked as a date rather than
    as the bare number 23 — the two resolve differently and the date is the
    stronger claim.
    """
    spans: list[str] = []
    consumed: list[tuple[int, int]] = []

    def take(pattern: re.Pattern[str], text: str) -> None:
        for match in pattern.finditer(text):
            start, end = match.span()
            # Longest-first: a span already inside one that was taken is part
            # of the same fact, not a second one. This is what lets a whole
            # phone number be checked as one token rather than as its groups.
            if any(s <= start and end <= e for s, e in consumed):
                continue
            consumed.append((start, end))
            spans.append(match.group(0))

    take(_PROPER, draft)
    lowered = draft.casefold()
    # Spelled-out dates before `_DATE`: "veintitres de noviembre" has no digit,
    # so `_DATE` cannot see it, and taking it first keeps "de noviembre" from
    # being re-taken as part of a weaker span.
    take(_SPELLED_DATE, lowered)
    take(_DATE, lowered)
    take(_PHONE, lowered)
    take(_TIME, lowered)
    # Before `_NUMBER`, because the match is the whole "consultorio 4" span and
    # taking it first stops a two-digit room being counted twice.
    take(_UNIT_NUMBER, lowered)
    take(_NUMBER, lowered)
    # Last: a weekday inside an already-taken date span is part of that date,
    # not a second claim.
    take(_WEEKDAY, lowered)
    return spans


def fact_spans(text: str) -> list[str]:
    """The fact-shaped spans in some text: what the provenance stage would ask
    a fact to resolve. Used to register what a clinic's own configured wording
    contains (its address, its note) as verified, since the clinic wrote it."""
    return _fact_tokens(text)


def check_provenance(draft: str, facts: VerifiedFacts) -> list[Finding]:
    """Stage 1. Every fact-shaped token resolves to `verified_facts`."""
    allowed = facts.tokens()
    findings: list[Finding] = []
    for span in _fact_tokens(draft):
        token = normalise(span)
        if token in allowed or token in _STOPWORDS:
            continue
        findings.append(Finding(Reason.FABRICATED_FACT, span, "not present in verified_facts"))
    return findings


#: What a model may never write, because ADR-02 gives it no facts to write.
#: Stricter than provenance on purpose: provenance asks "does this resolve to
#: a verified fact", which a model *copying* the right date would pass. The
#: model is handed no date, so any date, time, number or name it writes is one
#: it made up -- even a correct-looking one.
_ANY_DIGIT = re.compile(r"\d")
_MONTH = re.compile(
    r"\b(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|setiembre|"
    r"octubre|noviembre|diciembre)\b"
)
_RELATIVE_DAY = re.compile(r"\b(?:hoy|manana|ayer|anoche|pasado manana)\b")
_SPELLED_NUMBER = re.compile(
    r"\b(?:dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce|trece|catorce|"
    r"quince|dieciseis|diecisiete|dieciocho|diecinueve|veinte|veinti\w+|treinta|"
    r"cuarenta|cincuenta|sesenta|media hora)\b"
)
_CONTACT = re.compile(r"@|https?:|www\.")


def check_authored(authored: str) -> list[Finding]:
    """Stage 0, for model-written wording only: it states no fact at all.

    ADR-02: "a deterministic validator rejects any draft whose free text
    contains a date, time, number or doctor name." Facts are appended by code
    after this check, so anything fact-shaped here came from the model.
    """
    # On one line first, so a name a model broke across two lines is still one name.
    authored = " ".join(authored.split())
    lowered = normalise(authored)
    spans = list(_fact_tokens(authored))
    for pattern in (_ANY_DIGIT, _MONTH, _RELATIVE_DAY, _SPELLED_NUMBER, _CONTACT):
        spans.extend(match.group(0) for match in pattern.finditer(lowered))
    return [
        Finding(Reason.FABRICATED_FACT, span, "model-written text may state no fact (ADR-02)")
        for span in dict.fromkeys(spans)
    ]


def check_clinic_text(text: str) -> list[Finding]:
    """What a clinic may not configure into its own messages: medical advice
    (rule 5) and clinical preparation. Its address, its requirements and its
    prices are its own to state, so the claims-no-fact-supports group does not
    apply to them; that group exists for text a model wrote."""
    lowered = normalise(text)
    findings = [
        Finding(Reason.MEDICAL_ADVICE, match.group(0), label)
        for pattern, label in _COMPILED
        if (match := pattern.search(lowered))
    ]
    findings.extend(
        Finding(Reason.MEDICAL_ADVICE, match.group(0), label)
        for pattern, label in _COMPILED_UNVERIFIABLE
        if label == "preparation" and (match := pattern.search(lowered))
    )
    return findings


def _without_clinic_wording(text: str, facts: VerifiedFacts) -> str:
    """The text with the clinic's own configured wording blanked out.

    The approved sentence about what to bring is the client's own wording. The address and
    the note are verified facts: what they say is the clinic's
    statement, not a claim somebody invented. Removing them before the
    claims-no-fact-supports patterns run is what keeps "Traiga su orden médica"
    from being refused as an invented precondition, while the same sentence
    anywhere else in a message still is.
    """
    owned = {
        normalise(written)
        for written in (
            ATTENDANCE_SENTENCE,
            facts.clinic_note,
            facts.location_address,
            (facts.location_address or "").rstrip(". "),
        )
        if written
    }
    for wording in sorted(owned, key=len, reverse=True):
        text = text.replace(wording, " ")
    return text


def check_forbidden(draft: str, facts: VerifiedFacts | None = None) -> list[Finding]:
    """Stage 2. Medical advice, dosage, diagnosis (rule 5), and claims no fact
    could support.

    The second group is here rather than in stage 1 because stage 1 resolves
    *tokens* against the fact set, and these state something without producing
    a token to resolve: a price, a link, a precondition on attending. All three
    passed the token scanner while telling the patient something the clinic
    never said -- an invented fee, a fake confirmation URL, an instruction to
    fast. They are refused by shape, because `verified_facts` has no field that
    could ever justify one.
    """
    text = normalise(draft)
    findings = [
        Finding(Reason.MEDICAL_ADVICE, match.group(0), label)
        for pattern, label in _COMPILED
        if (match := pattern.search(text))
    ]
    unverifiable_text = _without_clinic_wording(text, facts) if facts is not None else text
    findings.extend(
        Finding(Reason.FABRICATED_FACT, match.group(0), label)
        for pattern, label in _COMPILED_UNVERIFIABLE
        if label == "preparation" and (match := pattern.search(text))
    )
    findings.extend(
        Finding(Reason.FABRICATED_FACT, match.group(0), label)
        for pattern, label in _COMPILED_UNVERIFIABLE
        if label != "preparation" and (match := pattern.search(unverifiable_text))
    )
    return findings


def check_omission(draft: str, facts: VerifiedFacts, kind: MessageKind) -> list[Finding]:
    """Stage 3. The facts this message type must carry are actually in it."""
    findings: list[Finding] = []
    present = {normalise(span) for span in _fact_tokens(draft)}

    for name in REQUIRED[kind]:
        value = getattr(facts, name, None)
        if not value:
            # The fact itself is missing upstream, which is a tool failure
            # rather than a drafting failure. Still a rejection: the message
            # cannot be complete without it.
            findings.append(Finding(Reason.MISSING_REQUIRED_FACT, name, "not in verified_facts"))
            continue
        # Whole and as it is: part of a link, or one in capitals, opens nothing.
        stated = value in draft if name == "video_link" else _mentions(name, facts, present)
        if not stated:
            findings.append(Finding(Reason.MISSING_REQUIRED_FACT, name, "absent from draft"))
    return findings


def _mentions(name: str, facts: VerifiedFacts, present: Iterable[str]) -> bool:
    """Does the draft state this required fact in any rendered form?"""
    seen = set(present)
    if name == "appointment_starts_at" and facts.appointment_starts_at:
        slot = facts.all_times()[0]
        # Any rendered form of the moment counts as stating it. A draft saying
        # "a las 10:30" has told the patient when to come as surely as
        # "10:30 a.m." did, and demanding one spelling here would reject
        # correct drafts -- the behaviour stage 1 already has to tolerate.
        local = slot.starts_at.astimezone(BOGOTA)
        forms = {
            normalise(slot.time_text),
            normalise(slot.date_text),
            normalise(f"{local.hour % 12 or 12}:{local.minute:02d}"),
            normalise(f"{local.hour:02d}:{local.minute:02d}"),
        }
        return bool(seen & forms)
    if name == "offered_slots":
        return any(
            normalise(s.time_text) in seen or normalise(s.date_text) in seen
            for s in facts.offered_slots
        )
    value = getattr(facts, name, None)
    if not isinstance(value, str):
        return False
    whole = normalise(value)
    return whole in seen or any(whole in s or s in whole for s in seen)


def validate(draft: str, facts: VerifiedFacts, kind: MessageKind) -> Verdict:
    """Run stages 1-3. First rejecting stage wins (ADR-22).

    Returning on the first failing stage is deliberate rather than an
    optimisation: a draft that fabricates a date and also gives dosage advice
    needs one clear reason to retry against, and a retry handed three codes at
    once tends to fix none of them.
    """
    # Written out rather than looped so each stage runs only if the one before
    # it passed. The stages are cheap and pure, so evaluating all three would
    # be harmless -- but then the first-stage-wins rule would live in the
    # return statement rather than in the control flow, and the next person to
    # add a stage with a cost would not notice.
    wording = draft.replace(facts.video_link, " ") if facts.video_link else draft
    if findings := check_provenance(wording, facts):
        return Verdict(approved=False, findings=tuple(findings))
    if findings := check_forbidden(wording, facts):
        return Verdict(approved=False, findings=tuple(findings))
    if findings := check_omission(draft, facts, kind):
        return Verdict(approved=False, findings=tuple(findings))
    return Verdict(approved=True)
