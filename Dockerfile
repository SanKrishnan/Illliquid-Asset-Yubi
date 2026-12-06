FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
RUN pip install --upgrade pip==24.3.1 && pip install -e .

COPY src/ ./src/
COPY tests/ ./tests/
COPY README.md SUBMISSION.md ./

CMD ["python", "-m", "src.cli", "--run-all"]