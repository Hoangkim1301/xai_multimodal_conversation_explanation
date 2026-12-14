# Postgres 18 with pgvector (dense search, HNSW) and pg_textsearch (BM25, used by a later ticket).
# Built from the phase-0 spike (spikes/document-rag/Dockerfile.postgres, ADR 0006). The
# extension tag is pinned; the build compiles pg_textsearch from source, so a cold build takes
# a few minutes. Credentials come from the compose environment; the image has no default secret.
FROM postgres:18-bookworm AS build
ARG PG_TEXTSEARCH_REF=v1.6.0
RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential git ca-certificates \
      postgresql-server-dev-18 \
 && git clone --depth 1 --branch ${PG_TEXTSEARCH_REF} \
      https://github.com/timescale/pg_textsearch.git /src/pg_textsearch \
 && make -C /src/pg_textsearch \
 && make -C /src/pg_textsearch install DESTDIR=/out

FROM postgres:18-bookworm
RUN apt-get update \
 && apt-get install -y --no-install-recommends postgresql-18-pgvector \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /out/ /
CMD ["postgres", "-c", "shared_preload_libraries=pg_textsearch"]
