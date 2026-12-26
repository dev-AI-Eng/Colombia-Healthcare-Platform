"""Email over SMTP: the no-reply ladder's email fallback (M4).

SMTP because every email provider accepts it, so choosing one is configuration, not
code. Synchronous, like the WhatsApp client: the caller runs it in a worker thread.
"""

from __future__ import annotations

import smtplib
import ssl
from email.message import EmailMessage
from email.utils import make_msgid

from src.core.config import Settings


class SmtpSender:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        sender: str,
        username: str = "",
        password: str = "",
        starttls: bool = True,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._host, self._port, self._sender = host, port, sender
        self._username, self._password = username, password
        self._starttls, self._timeout = starttls, timeout_seconds

    def send_text(self, *, to: str, text: str, subject: str = "") -> str:
        message = EmailMessage()
        message["From"] = self._sender
        message["To"] = to
        message["Subject"] = subject
        message_id = make_msgid()
        message["Message-ID"] = message_id
        message.set_content(text)
        with smtplib.SMTP(self._host, self._port, timeout=self._timeout) as server:
            if self._starttls:
                # A verifying context: with none, smtplib encrypts without checking whose
                # certificate it is, and a reminder could be read by whoever is in between.
                server.starttls(context=ssl.create_default_context())
            if self._username:
                server.login(self._username, self._password)
            try:
                server.send_message(message)
            except smtplib.SMTPRecipientsRefused as error:
                # Its text is the patient's address, and the caller logs what fails.
                codes = sorted({code for code, _ in error.recipients.values()})
                raise ConnectionError(f"the mail server refused the address: {codes}") from None
        return message_id


def from_settings(settings: Settings) -> SmtpSender | None:
    """The configured sender, or None when no SMTP host and From address are set."""
    if not (settings.smtp_host and settings.smtp_from):
        return None
    return SmtpSender(
        host=settings.smtp_host,
        port=settings.smtp_port,
        sender=settings.smtp_from,
        username=settings.smtp_username,
        password=settings.smtp_password.get_secret_value(),
        starttls=settings.smtp_starttls,
    )
