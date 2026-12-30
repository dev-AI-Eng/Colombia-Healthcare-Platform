"""English for the words the downloaded report and audit files print.

The screen is localized by the frontend's own copy; a file is built here, so its
words live here too. The data cells (names, documents, dates, status/channel
codes) are language-neutral and pass through untouched -- only the fixed chrome
(headers, figures, rates, formulas, action/resource/detail labels, covers) is
translated.

ponytail: one request-scoped ContextVar instead of threading a locale through a
dozen builder functions; `t()` is keyed on the Spanish string, so an untranslated
label degrades to Spanish (safe, never English leaking) and a data cell that is
not a known label passes through. Default locale is "es", so the files are
byte-identical until "en" is asked for -- the two download guard tests stay green.
Upgrade path: if these ever drift from the frontend copy, generate both from one
table. They rarely change, so two small tables is cheaper than a build step.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Final

_locale: ContextVar[str] = ContextVar("export_locale", default="es")


def set_export_locale(locale: str | None) -> None:
    """Set the language for the file built in this request. Anything but "en" is "es"."""
    _locale.set("en" if locale == "en" else "es")


def english() -> bool:
    return _locale.get() == "en"


def tr(es: str, en: str) -> str:
    """An inline label in the chosen language."""
    return en if english() else es


def t(es: str | None) -> str | None:
    """A fixed label (from a dict value or a header) in the chosen language.

    Unknown Spanish stays Spanish, so a data cell routed through here is unchanged;
    None passes through (an empty figure/side cell).
    """
    return _EN.get(es, es) if english() and es is not None else es


#: Spanish -> English for every fixed label the files print. Grouped by source.
_EN: Final[dict[str, str]] = {
    # reporting: funnel figures
    "Agendadas": "Scheduled",
    "Ofrecidas": "Offered",
    "Confirmadas": "Confirmed",
    "Reprogramadas": "Rescheduled",
    "Canceladas": "Cancelled",
    "No asistió": "No-show",
    "Completadas": "Completed",
    # reporting: rate names
    "Confirmación %": "Confirmation %",
    "Cancelación %": "Cancellation %",
    "Inasistencia %": "No-show %",
    "Cumplimiento %": "Compliance %",
    # reporting: cancellation sides, and the doctor-table composed headers
    "paciente": "patient",
    "médico": "doctor",
    "clínica": "clinic",
    "sin indicar": "unspecified",
    "Canceladas por paciente": "Cancelled by patient",
    "Canceladas por médico": "Cancelled by doctor",
    "Canceladas por clínica": "Cancelled by clinic",
    "Canceladas por sin indicar": "Cancelled by unspecified",
    # reporting: column headers passed through _head()
    "Cifra": "Figure",
    "Cantidad": "Count",
    "Indicador": "Indicator",
    "Valor": "Value",
    "Fórmula": "Formula",
    "Motivo": "Reason",
    "Quién": "Who",
    "Médico": "Doctor",
    "Especialidad": "Specialty",
    "Días agendados": "Days scheduled",
    "Días trabajados": "Days worked",
    "Citas": "Appointments",
    "Inicio registrado %": "Start recorded %",
    "Retraso medio (min)": "Mean delay (min)",
    "Sobretiempo medio (min)": "Mean overrun (min)",
    "Cita": "Appointment",
    "Fecha y hora": "Date and time",
    "Estado": "Status",
    "Paciente": "Patient",
    "Tipo doc.": "Doc. type",
    "Documento": "Document",
    "Teléfono": "Phone",
    "Correo": "Email",
    "Evento": "Event",
    "Cuándo": "When",
    "Canal": "Channel",
    "Cancelada por": "Cancelled by",
    # reporting: rate formulas (same English the screen shows; see dashboard formulas.ts)
    "confirmados ÷ (confirmados + no confirmados agendados) × 100": "confirmed ÷ (confirmed + unconfirmed scheduled) × 100",  # noqa: RUF001
    "cancelados ÷ total agendado × 100": "cancelled ÷ total scheduled × 100",  # noqa: RUF001
    "no asistió ÷ (completados + no asistió) × 100": "no-show ÷ (completed + no-show) × 100",  # noqa: RUF001
    "completados ÷ total agendado × 100": "completed ÷ total scheduled × 100",  # noqa: RUF001
    # reporting: doctor-report definitions
    "días distintos con al menos una cita no cancelada": "distinct days with at least one non-cancelled appointment",
    (
        "días distintos con al menos una cita completada o con llegada registrada "
        "(Check-in); un día sin registro no cuenta como trabajado"
    ): (
        "distinct days with at least one completed appointment or a recorded arrival "
        "(Check-in); a day with no record does not count as worked"
    ),
    (
        "cancelaciones según de quién vino: paciente, médico o clínica; "
        "'sin indicar' cuando el personal no lo registró"
    ): (
        "cancellations by who they came from: patient, doctor, or clinic; "
        "'unspecified' when staff did not record it"
    ),
    # audit: column headings
    "Fecha y hora (Colombia)": "Date and time (Colombia)",
    "Acción": "Action",
    "Sobre qué": "On what",
    "Tipo de actor": "Actor type",
    "Resultado": "Result",
    "Datos completos": "Full data",
    "Detalle": "Detail",
    "No. de registro": "Record no.",
    # audit: actions
    "Consulta": "Read",
    "Creación": "Creation",
    "Cambio": "Change",
    "Eliminación": "Deletion",
    "Revelación": "Disclosure",
    "Inicio de sesión": "Sign-in",
    "Cierre de sesión": "Sign-out",
    "Exportación pedida": "Export requested",
    "Exportación aprobada": "Export approved",
    "Exportación rechazada": "Export rejected",
    "Exportación generada": "Export generated",
    "Exportación descargada": "Export downloaded",
    # audit: actor kinds
    "Personal": "Staff",
    "Sistema": "System",
    "Agente": "Agent",
    # audit: automatic actors
    "Generación de exportaciones": "Export generation",
    "Seguimiento de recordatorios sin respuesta": "No-response reminder follow-up",
    "Operador de la plataforma": "Platform operator",
    "Envío de recordatorios": "Reminder dispatch",
    "Datos de prueba": "Test data",
    "Tareas automáticas": "Automatic tasks",
    "Envío de chequeos de bienestar": "Wellness check-in dispatch",
    "Envío de enlaces de video": "Video link dispatch",
    "Agente de WhatsApp": "WhatsApp agent",
    # audit: resources
    "Sección de administración": "Administration section",
    "Cita fuera del horario": "Appointment outside hours",
    "Bitácora de accesos": "Access log",
    "Protocolos de la clínica": "Clinic protocols",
    "Equipo de anestesiología": "Anaesthesiology team",
    "Quirófanos": "Operating rooms",
    "autorización del paciente confirmada": "patient's authorization confirmed",
    "duplicado": "duplicate",
    "venció el plazo de conservación": "retention period expired",
    "solicitud de supresión del paciente": "patient's erasure request",
    "subido por error": "uploaded by mistake",
    "registrado por error": "registered by mistake",
    "documentos escaneados eliminados": "scanned records erased",
    "Configuración de la clínica": "Clinic settings",
    "Clínica": "Clinic",
    "Autorizaciones": "Authorizations",
    "Conversación": "Conversation",
    "Exportación de datos completos": "Full-data export",
    "Excepciones del horario de un médico": "Exceptions to a doctor's hours",
    "Mensaje enviado por el personal": "Message sent by staff",
    "Documentos escaneados": "Scanned documents",
    "Casos pendientes": "Pending cases",
    "Archivo importado": "Imported file",
    "Fechas ofrecidas": "Offered dates",
    "Pacientes": "Patients",
    "Teléfonos de contacto": "Contact phones",
    "Reportes": "Reports",
    "Filas de un archivo importado": "Rows of an imported file",
    "Cirugías": "Surgeries",
    "Sesiones de telemedicina": "Telemedicine sessions",
    "Conversiones de un archivo importado": "Conversions of an imported file",
    "Cuentas del personal": "Staff accounts",
    "Notas de voz": "Voice notes",
    "Chequeos de bienestar": "Wellness check-ins",
    # audit: which report
    "detalle de citas": "appointment detail",
    "por médico": "by doctor",
    "seguimiento": "follow-up",
    "puntualidad": "punctuality",
    "retorno de la inversión": "return on investment",
    "resumen": "summary",
    "por zona": "by zone",
    # audit: detail keys
    "caso": "case",
    "cambió": "changed",
    "citas hasta": "appointments until",
    "hecho": "event",
    "exportación": "export",
    "no era correcto": "was not correct",
    "formato": "format",
    "cuenta bloqueada": "account locked",
    "resultados": "matches",
    "motivo": "reason",
    "pedida por": "requested by",
    "rol": "role",
    "registros": "records",
    "filas": "rows",
    "búsqueda por": "search by",
    "aprobada por": "approved by",
    "huella del archivo": "file fingerprint",
    "citas desde": "appointments from",
    "referencia": "reference",
    "verificado por": "verified by",
    # audit: detail words (account changes and shown/searched/changed fields)
    "acceso restablecido por el operador": "access restored by the operator",
    "cuenta activada": "account activated",
    "administración": "administration",
    "código": "code",
    "cuenta cerrada": "account closed",
    "cuenta vinculada a un médico": "account linked to a doctor",
    "cuenta desvinculada de un médico": "account unlinked from a doctor",
    "cuenta reabierta": "account reopened",
    "cuenta creada": "account created",
    "contraseña": "password",
    "acceso restablecido": "access restored",
    "personal": "staff",
    "minutos de anticipación": "minutes early",
    "cita": "appointment",
    "audio": "audio",
    "texto redactado": "drafted text",
    "fecha de nacimiento": "birth date",
    "documento": "document",
    "tipo de documento": "document type",
    "correo": "email",
    "correo del médico": "doctor's email",
    "correo del paciente": "patient's email",
    "enlace del médico": "doctor's link",
    "enlace del paciente": "patient's link",
    "EPS": "EPS",
    "segunda aprobación de exportaciones": "export second approval",
    "apellidos": "family names",
    "nombres": "given names",
    "direcciones": "addresses",
    "tipo de mensaje": "message kind",
    "municipio": "municipality",
    "nombre": "name",
    "barrio": "neighborhood",
    "teléfono": "phone",
    "respuesta": "reply",
    "nota de cierre": "closing note",
    "revocación": "revocation",
    "nombre del segundo contacto": "second contact name",
    "teléfono del segundo contacto": "second contact phone",
    "mensajes de texto (SMS)": "text messages (SMS)",
    "estado": "status",
    "número de WhatsApp": "WhatsApp number",
    # audit: export reasons, lowercased as they appear in the detail words
    "solicitud del paciente": "patient request",
    "solicitud de una autoridad": "authority request",
    "cambio de sistema": "system migration",
    "continuidad de la atención": "continuity of care",
    "auditoría interna": "internal audit",
    "otro": "other",
}
