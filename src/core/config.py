"""Application settings.

Values are resolved by pydantic-settings in this order, highest priority first:

1. Process environment variables.
2. The `.env` file in the working directory.
3. Secret files in the directory named by the `SECRETS_DIR` environment
   variable: one file per setting, named after the field (for example
   `postgres_password`). Docker secrets, the Kubernetes Secrets Store CSI
   driver and Vault Agent all deliver secrets in this form, so a secrets
   manager can supply credentials without code changes (ADR-10).
4. The defaults declared below.

Two database identities are used deliberately:

* `postgres_*` is the owner account. It creates the database, runs migrations
  and owns the schema. It is used only by `main.py` and Alembic.
* `app_db_*` is the runtime account the API and the seeder connect as.
  `bootstrap.ensure_runtime_role` creates it. The initial migration grants it
  SELECT/INSERT/UPDATE/DELETE on `app` tables and only SELECT/INSERT on the
  audit log; `ensure_checkpoint_schema` grants it access to checkpoint tables.

In staging and production the API and the worker run without the owner's
password: only the one-off migration step receives it.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

AppEnv = Literal["local", "ci", "staging", "production"]

#: libpq's values. The first three accept a connection that is not encrypted.
SslMode = Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"]

_PLACEHOLDER_PREFIXES = ("local-dev-", "placeholder-", "test-", "ci-", "change-me")
_MIN_KEY_LENGTH = 32


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: AppEnv = "local"
    log_level: str = "INFO"

    # Owner account: database creation and migrations only.
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "clinic"
    postgres_user: str = "postgres"
    postgres_password: SecretStr = SecretStr("")

    # Runtime account used by the API and the seeder.
    app_db_user: str = "clinic_app"
    app_db_password: SecretStr = SecretStr("")

    # Encryption of the connection to PostgreSQL. Staging and production refuse to
    # start on a mode that accepts an unencrypted one. The certificate is the
    # authority that signed the server's, which `verify-full` checks.
    postgres_sslmode: SslMode = "prefer"
    postgres_sslrootcert: str = ""

    # Column encryption and blind-index keys. See src/core/crypto.py.
    phi_encryption_key: SecretStr = SecretStr("")
    phi_blind_index_key: SecretStr = SecretStr("")

    # Keys the audit chain. Whoever holds it can forge a chain, so in staging and
    # production it belongs to a different secret store than the database
    # password: an attacker with database write access must not also hold it.
    audit_chain_key: SecretStr = SecretStr("")

    # Where chain anchors are also written, one file each, for the backup job to copy to
    # storage that refuses changes (ADR-09). Empty: anchors live only in the database and
    # the application log, which is a developer's machine.
    audit_anchor_dir: str = ""

    # ADR-11 / ADR-15 gate. While false, only synthetic data may be processed.
    allow_real_patient_data: bool = False

    # Where people open the dashboard. The operator command prints the
    # activation link of a new account with it, and telemedicine its join links.
    app_base_url: str = "http://localhost:3000"

    # Outside synthetic-data mode: the Host names the API answers to, comma separated
    # (empty: any), and the addresses or networks whose X-Forwarded-For is believed. The
    # dashboard's server forwards the browser's address in that header, so the rate limit
    # and the audit log see the person and not the server.
    allowed_hosts: str = ""
    forwarded_allow_ips: str = "127.0.0.1"

    # The certificate the API serves, when the dashboard reaches it across a network.
    # Both or neither.
    api_tls_cert: str = ""
    api_tls_key: str = ""

    # Operations (src/workers/monitor.py). No address: a failing check is only logged. The
    # heartbeat is a URL an outside service expects to be called; its silence is the alarm
    # for the one failure the worker cannot report, its own.
    alert_email_to: str = ""
    heartbeat_url: str = ""
    #: Written by the backup job after each run (deploy/backup).
    backup_status_file: str = ""

    # Per client address, over a sliding minute. Sized for patients messaging a
    # clinic, which is what faces the network in production.
    #
    # `None` means "decide from the mode", which is the default: see
    # `effective_rate_limit_per_minute`. Setting it pins the number in every
    # mode, which is what a deployment behind a proxy wants.
    rate_limit_per_minute: int | None = Field(default=None, ge=1)

    # How long a conversation's checkpoints are kept. They hold patient data, so
    # the retention sweep deletes them once a conversation has been idle this
    # long (see src/conversation/checkpointer.py).
    checkpoint_retention_days: int = Field(default=30, ge=1)

    # Column mapping may ask a model about a column the dictionary and fuzzy
    # matcher could not resolve. Both keys are optional: with neither set the
    # importer still works, and those columns go to the human instead. Nothing
    # here ever carries a patient's value — see src/onboarding/llm.py.
    openai_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    # A small, cheap model is right for this: the task is picking one of about
    # a dozen candidate fields, not reasoning.
    mapping_model_openai: str = "gpt-5-mini"
    mapping_model_groq: str = "openai/gpt-oss-120b"
    groq_base_url: str = "https://api.groq.com/openai/v1"
    # Per call. A mapping proposal that takes longer than this is not worth
    # waiting for inside a request a person is watching.
    mapping_timeout_seconds: float = Field(default=30.0, gt=0)

    # M3's conversation pipeline. The generator drafts and the evaluator judges,
    # and they must come from **different model families**: self-preference bias
    # is measured and real, so a model grading its own prose is not a second
    # opinion. Defaults put the generator on OpenAI and the judge on Alibaba's
    # Qwen, served by Groq through the same SDK. Groq also serves
    # `openai/gpt-oss-120b`, but OpenAI built it, so it is the generator's
    # family and must not judge it. Qwen is a Groq *preview* model, which Groq
    # may withdraw at short notice; the judge then fails closed, and the catch
    # rate must be measured again on its replacement. With neither key set
    # both fall back to deterministic behaviour and the graph still runs end
    # to end (§6: tests never call a provider).
    generator_model: str = "gpt-5-mini"
    evaluator_model: str = "qwen/qwen3.8-27b"
    #: A patient is waiting on this, so it is far tighter than the import's.
    conversation_timeout_seconds: float = Field(default=12.0, gt=0)

    # M4's WhatsApp channel (Meta Cloud API). All three are secrets and arrive like every
    # other one: the environment, `.env`, or a file in SECRETS_DIR (rule 6). With no app
    # secret the webhook refuses every request rather than accept unsigned traffic. The
    # API version is a setting because Meta retires versions: re-check it at deploy.
    whatsapp_app_secret: SecretStr = SecretStr("")
    whatsapp_verify_token: SecretStr = SecretStr("")
    whatsapp_access_token: SecretStr = SecretStr("")
    whatsapp_api_version: str = "v23.0"

    # M4's email fallback, over SMTP: every email provider accepts it, so no provider is
    # chosen by this code. No host means no email fallback, and the no-reply ladder goes
    # to the next step instead. The password is a secret like the others (rule 6).
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = ""
    smtp_password: SecretStr = SecretStr("")
    #: The From address. Required with a host: a mail with no sender is refused by most servers.
    smtp_from: str = ""
    #: STARTTLS on the submission port. Off only for a local test server.
    smtp_starttls: bool = True

    # M4's voice: speech to text for voice notes in, text to speech for voice replies out.
    # Any OpenAI-compatible endpoint (OpenAI, Groq, a self-hosted server); the base URL is
    # empty for OpenAI itself. No key or no model means the feature is off: a voice note is
    # answered by asking the patient to write, and no voice reply is made. The provider is
    # the client's to choose after the accuracy test, and his counsel's to approve.
    speech_to_text_api_key: SecretStr = SecretStr("")
    speech_to_text_base_url: str = ""
    #: A Whisper-family model: the transcriber needs its `verbose_json` answer.
    speech_to_text_model: str = ""
    text_to_speech_api_key: SecretStr = SecretStr("")
    text_to_speech_base_url: str = ""
    text_to_speech_model: str = ""
    text_to_speech_voice: str = ""
    #: The document OCR engine (M8). A vision model reached through the OpenAI-compatible
    #: SDK; no key or model means OCR is unavailable and typed pages cannot be read.
    document_ocr_api_key: SecretStr = SecretStr("")
    document_ocr_base_url: str = ""
    document_ocr_model: str = ""

    #: Who hosts the video consultations (M9): a Jitsi Meet server and its https address.
    #: Empty: placeholder rooms on a developer's machine, and no sessions anywhere else.
    telemedicine_provider: Literal["", "jitsi"] = ""
    telemedicine_base_url: str = ""

    @property
    def mapping_llm_available(self) -> bool:
        """Whether a model can be asked about an ambiguous column at all."""
        return bool(self.openai_api_key.get_secret_value() or self.groq_api_key.get_secret_value())

    @property
    def conversation_llm_available(self) -> bool:
        """Whether the generator and an independent judge can both be reached.

        Both keys, not either: one key means one family, and an evaluator from
        the generator's own family is the failure mode CLAUDE.md §11 names.
        Without both, the graph uses its templated path, which is a complete
        and safe behaviour rather than a degraded one.
        """
        return bool(self.openai_api_key.get_secret_value() and self.groq_api_key.get_secret_value())

    @property
    def synthetic_data_mode(self) -> bool:
        """True in local and CI while real patient data is disabled.

        Enables what is only safe on a developer's machine or a CI runner: the
        interactive API documentation, the plain HTML import screens and
        `--reset-db`. Synthetic seeding is broader; see `synthetic_seeding_allowed`.
        """
        return self.app_env in ("local", "ci") and not self.allow_real_patient_data

    #: Requests per minute per client address in production. One clinic is one
    #: address: ten people whose screens refresh by themselves, several API calls
    #: per page, and Meta delivers a morning's replies in bursts. A program
    #: reading the API is stopped; a busy reception is not.
    PRODUCTION_RATE_LIMIT: ClassVar[int] = 1200

    #: In synthetic-data mode the callers are a developer, a browser and the
    #: dashboard's own server, all on loopback, and the test suites make
    #: hundreds of calls a minute. A limit is still applied rather than removed,
    #: so the middleware stays on the same path it takes in production and a
    #: runaway loop still stops.
    SYNTHETIC_RATE_LIMIT: ClassVar[int] = 6000

    #: Attempts per minute per address at the routes that test a password, a code
    #: or an activation link. Each costs half a second of processor time by
    #: design, and an account locks after five failures; this bounds one address
    #: trying many accounts.
    SIGN_IN_RATE_LIMIT: ClassVar[int] = 20

    @property
    def effective_rate_limit_per_minute(self) -> int:
        """The limit to apply, from the setting or from the mode.

        An explicit `RATE_LIMIT_PER_MINUTE` always wins, so a deployment can pin
        it. With nothing set, production gets the strict number and a developer's
        machine gets one that does not throttle the dashboard or the test suite.
        """
        if self.rate_limit_per_minute is not None:
            return self.rate_limit_per_minute
        return self.SYNTHETIC_RATE_LIMIT if self.synthetic_data_mode else self.PRODUCTION_RATE_LIMIT

    @property
    def synthetic_seeding_allowed(self) -> bool:
        """True in every environment until real patient data is enabled (ADR-11).

        Until the compliance gate is signed, staging and production hold only
        synthetic data too, so they must be seedable. Once real data is enabled,
        synthetic records would be mixed with real ones, so seeding stops.
        """
        return not self.allow_real_patient_data

    @property
    def admin_database_url(self) -> URL:
        return self._url(self.postgres_user, self.postgres_password)

    @property
    def app_database_url(self) -> URL:
        return self._url(self.app_db_user, self.app_db_password)

    def conninfo(self, *, admin: bool, dbname: str | None = None) -> str:
        """A libpq connection string for a direct psycopg connection."""
        user, password = (
            (self.postgres_user, self.postgres_password)
            if admin
            else (self.app_db_user, self.app_db_password)
        )
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=dbname or self.postgres_db,
            user=user,
            password=password.get_secret_value(),
            **self._ssl,
        )

    @property
    def _ssl(self) -> dict[str, str]:
        ssl: dict[str, str] = {"sslmode": self.postgres_sslmode}
        if self.postgres_sslrootcert:
            ssl["sslrootcert"] = self.postgres_sslrootcert
        return ssl

    def _url(self, user: str, password: SecretStr) -> URL:
        # URL.create escapes special characters in the password, which string
        # formatting would not.
        return URL.create(
            drivername="postgresql+psycopg",
            username=user,
            password=password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
            query=self._ssl,
        )

    @model_validator(mode="after")
    def _video_needs_an_address(self) -> Settings:
        if self.telemedicine_provider and not self.telemedicine_base_url.startswith("https://"):
            raise ValueError("telemedicine_base_url must be the https address of the video server")
        return self

    @model_validator(mode="after")
    def _require_real_secrets_outside_local(self) -> Settings:
        """Refuse to start staging or production on missing or placeholder secrets."""
        if self.app_env not in ("staging", "production"):
            return self
        for name in ("phi_encryption_key", "phi_blind_index_key", "audit_chain_key"):
            value = getattr(self, name).get_secret_value()
            if len(value) < _MIN_KEY_LENGTH or value.startswith(_PLACEHOLDER_PREFIXES):
                raise ValueError(
                    f"{name} must be a random secret of at least {_MIN_KEY_LENGTH} characters "
                    f"supplied by the secrets manager when APP_ENV={self.app_env}."
                )
        runtime = self.app_db_password.get_secret_value()
        if not runtime or runtime.startswith(_PLACEHOLDER_PREFIXES):
            raise ValueError(
                f"app_db_password is missing or a placeholder while APP_ENV={self.app_env}."
            )
        # The owner's password may be absent, and should be: only the migration step has it,
        # and `bootstrap` refuses to run without one. A placeholder is still a mistake.
        if self.postgres_password.get_secret_value().startswith(_PLACEHOLDER_PREFIXES):
            raise ValueError(f"postgres_password is a placeholder while APP_ENV={self.app_env}.")
        if self.postgres_sslmode in ("disable", "allow", "prefer"):
            raise ValueError(
                f"postgres_sslmode={self.postgres_sslmode} accepts an unencrypted connection; use "
                f"require, verify-ca or verify-full when APP_ENV={self.app_env}."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    secrets_dir = os.environ.get("SECRETS_DIR")
    if secrets_dir and Path(secrets_dir).is_dir():
        # `_secrets_dir` is a pydantic-settings init option that mypy cannot see.
        return Settings(_secrets_dir=secrets_dir)  # type: ignore[call-arg]
    return Settings()
