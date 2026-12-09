# Same Python minor version as the tested environment (3.14) so the pinned wheels match.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
# libgomp is required by LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt "psycopg[binary]"
COPY pyproject.toml .
COPY src ./src
COPY configs ./configs
COPY ui ./ui
COPY scripts ./scripts
RUN pip install --no-deps -e . && useradd -m app && mkdir -p data artifacts reports && chown -R app /app
USER app

EXPOSE 8000 8501
# Default: API. The compose file overrides the command for the UI and the one-off pipeline job.
CMD ["uvicorn", "creditscore.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
