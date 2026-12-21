# syntax=docker/dockerfile:1.7

# One image, three roles (api, worker, reaper) selected by the command. They share
# every line of app/, so splitting them would mean keeping three images in step for
# no benefit -- and the benchmark depends on the worker running exactly the code the
# API validated against.

FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /srv

# Only the lockfile is needed to build the environment, and it is the one input that
# rarely changes -- torch is most of the image, so resolving it in its own layer means
# a code commit rebuilds seconds instead of minutes. Bind-mounting the manifests
# rather than COPYing them keeps them out of the layer entirely.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-dev --no-install-project


FROM python:3.13-slim-bookworm AS runtime

# Model weights live in the image. Downloading them on first job would make cold
# start depend on Hugging Face being reachable, and would have every worker in a
# scaled-up pool pull the same 90MB at once -- which is exactly the moment the
# scaling benchmark is measuring.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/srv/.venv/bin:$PATH" \
    HF_HOME=/opt/models \
    HF_HUB_OFFLINE=1

# Nothing here compiles or installs at runtime, so the image gets no build tooling
# and no shell utilities beyond what the base already has.
RUN groupadd --system --gid 1001 forge \
    && useradd --system --uid 1001 --gid forge --create-home forge

WORKDIR /srv

# Forge is a virtual project: no build backend, imports resolved from the working
# directory. So the environment is copied and the source is laid beside it, rather
# than the source being installed into site-packages.
COPY --from=builder --chown=forge:forge /srv/.venv /srv/.venv
COPY --chown=forge:forge app ./app
COPY --chown=forge:forge worker ./worker
COPY --chown=forge:forge migrations ./migrations
COPY --chown=forge:forge alembic.ini ./

ARG EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
# A heredoc, because a `python -c` continuation line starting with `from` is parsed
# as a Dockerfile FROM instruction.
#
# Behind a TLS-inspecting proxy the weights fail while the metadata succeeds: only
# the large file is redirected to a CDN host, and that host is re-signed by a root
# the image has no reason to trust. CORPORATE_CA_FILE supplies that root for this
# layer alone (see docker-compose.yml); the bundle is restored afterwards so the
# image itself stays on stock trust. Xet is off because its client reads neither
# certifi nor the system store, so it cannot be told about the proxy at all.
RUN --mount=type=secret,id=corporate_ca <<EOF
set -eu
mkdir -p /opt/models
bundle="$(python -c 'import certifi; print(certifi.where())')"
if [ -s /run/secrets/corporate_ca ]; then
    cp "$bundle" /tmp/certifi.orig
    cat /run/secrets/corporate_ca >> "$bundle"
fi
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 EMBEDDING_MODEL="${EMBEDDING_MODEL}" python - <<'PY'
import os
from sentence_transformers import SentenceTransformer

SentenceTransformer(os.environ["EMBEDDING_MODEL"], device="cpu")
PY
if [ -f /tmp/certifi.orig ]; then
    mv /tmp/certifi.orig "$bundle"
fi
chown -R forge:forge /opt/models
EOF

USER forge

EXPOSE 8000 9100

# Overridden per service in compose. uvicorn binds one process here: replicas are
# containers, not workers inside one, so a scrape hits one registry and multiprocess
# mode stays off (see app/metrics.py).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
