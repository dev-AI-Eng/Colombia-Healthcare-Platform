# Two images from one base, so pg_dump is always the version of the server it copies.
#
#   docker build --target db deploy/postgres
#   docker build --target backup deploy/postgres
FROM postgres:17-trixie AS base
# gosu is how the official image leaves root. These containers never are root.
RUN apt-get update && apt-get upgrade -y \
 && rm -rf /var/lib/apt/lists/* /usr/local/bin/gosu


FROM base AS db
RUN apt-get update \
 && apt-get install -y --no-install-recommends postgresql-17-pgaudit \
 && rm -rf /var/lib/apt/lists/* \
 && install -d -o postgres -g postgres -m 750 /var/log/clinic
COPY postgresql.conf pg_hba.conf /etc/clinic/
COPY --chmod=755 init.sh /docker-entrypoint-initdb.d/
COPY --chmod=755 start.sh passwords.sh /usr/local/bin/
USER postgres
ENTRYPOINT ["start.sh"]
CMD ["postgres", "-c", "config_file=/etc/clinic/postgresql.conf"]


FROM base AS backup
RUN apt-get update \
 && apt-get install -y --no-install-recommends age ca-certificates \
 && rm -rf /var/lib/apt/lists/*
COPY --from=rclone/rclone:1.76.1 /usr/local/bin/rclone /usr/local/bin/
COPY --chmod=755 backup.sh /usr/local/bin/
USER postgres
ENTRYPOINT []
CMD ["backup.sh"]
