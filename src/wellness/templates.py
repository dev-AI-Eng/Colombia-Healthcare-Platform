"""The two approved wellness templates: the check-in and the acknowledgment.

Both are fixed Spanish for Colombia (rule 10) and carry exactly one parameter,
the clinic's own display name -- never a patient fact. That is what keeps the
wellness flow out of the provenance stage and the generator entirely (ADR-06):
there is no patient data in the message to validate, and nothing is generated.

A changed body is a new Meta template name, never an edit, so the approved text
and the text we send cannot drift. Names are placeholders until the client
submits them to Meta; the bodies here are what must be submitted.
"""

from __future__ import annotations

from typing import Final

#: Meta template name for the scheduled check-in. Category Utility, language es.
CHECKIN_TEMPLATE: Final = "chequeo_bienestar"

#: Meta template name for the single reply acknowledgment. Category Utility, es.
ACK_TEMPLATE: Final = "chequeo_bienestar_respuesta"

#: The exact bodies submitted to Meta. {{1}} is the clinic's display name. Kept
#: here so a reviewer sees the approved wording beside the name it is sent under.
CHECKIN_BODY: Final = (
    "Hola. Desde {{1}} queremos saber cómo se ha sentido. "
    "Si lo desea, puede responder a este mensaje y un miembro de nuestro equipo "
    "le contactará. Este es un mensaje de bienestar general y no reemplaza una "
    "consulta médica."
)
ACK_BODY: Final = (
    "Gracias por su respuesta. Un miembro del equipo de {{1}} la revisará y le contactará pronto."
)


def checkin_params(clinic_name: str) -> tuple[str, ...]:
    """The ordered parameters for the check-in template: the clinic name only."""
    return (clinic_name,)


def ack_params(clinic_name: str) -> tuple[str, ...]:
    """The ordered parameters for the acknowledgment template: the clinic name only."""
    return (clinic_name,)
