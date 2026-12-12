FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 appgroup \
    && useradd --system --uid 1001 --gid appgroup --create-home appuser

WORKDIR /app

COPY pyproject.toml ./
RUN python -c "import tomllib, pathlib, subprocess, sys; deps = tomllib.loads(pathlib.Path('pyproject.toml').read_text())['project']['dependencies']; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--upgrade', 'pip', *deps])"

COPY --chown=appuser:appgroup ingestion ./ingestion
COPY --chown=appuser:appgroup features ./features
COPY --chown=appuser:appgroup ml ./ml
COPY --chown=appuser:appgroup api ./api

RUN mkdir -p /app/ml/artifacts \
    && chown -R appuser:appgroup /app/ml/artifacts

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
