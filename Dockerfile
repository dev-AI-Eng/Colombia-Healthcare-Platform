# The API, the worker and the migrations: one image, three commands (deploy/compose.yml).
#
#   docker build --target runtime .     staging and production
#   docker build --target seed .        the same plus Faker, to fill staging with invented data
FROM python:3.13-slim-trixie AS installed

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get upgrade -y && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, against an empty package, so a change of code reuses this layer. The
# lock is a constraint: the exact versions that were tested, and only the ones needed here.
COPY pyproject.toml requirements.lock ./
RUN mkdir src && touch src/__init__.py README.md \
 && pip install -c requirements.lock ".[scheduling,mapping]" \
 && pip uninstall -y clinic-scheduler

COPY alembic.ini main.py ./
COPY migrations ./migrations
COPY src ./src
# The server takes the deployment files from the image it is told to run (deploy/deploy.sh).
COPY deploy ./deploy

# The files stay root's: the process can read its own code and not change it.
RUN useradd --no-create-home --uid 10001 app

EXPOSE 8000
CMD ["python", "-m", "src.api.server", "--host", "0.0.0.0"]


FROM installed AS seed
RUN pip install -c requirements.lock faker
USER app


# Last, so it is what `docker build .` makes with no target: never the one with Faker.
FROM installed AS runtime
# Nothing here installs packages, and pip carries its own old copies of others.
RUN pip uninstall -y pip && rm -rf /usr/local/lib/python3.13/ensurepip
USER app
