# syntax=docker/dockerfile:1.7
FROM node:22-alpine AS web-build
WORKDIR /webapp
COPY webapp/package.json webapp/package-lock.json ./
RUN npm ci
COPY webapp/ ./
RUN npm run build

FROM python:3.11-slim AS python-build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY tune_coach/ ./tune_coach/
RUN python -m venv /opt/venv && /opt/venv/bin/pip install --no-cache-dir ".[web]"

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TUNE_COACH_WEB_DIST=/app/webapp/dist \
    NUMBA_CACHE_DIR=/tmp/tune-coach-numba
RUN apt-get update \
  && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
  && rm -rf /var/lib/apt/lists/* \
  && useradd --create-home --uid 10001 coach
COPY --from=python-build /opt/venv /opt/venv
WORKDIR /app
COPY --from=web-build /webapp/dist ./webapp/dist
USER coach
EXPOSE 8000
CMD ["tune-coach-web", "--host", "0.0.0.0"]
