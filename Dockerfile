FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8765

COPY pyproject.toml README.md ./
COPY knowscribe ./knowscribe
COPY profiles ./profiles
COPY skills ./skills
COPY KnowledgeVault ./KnowledgeVault

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir .

EXPOSE 8765

CMD ["knowscribe", "serve", "--vault", "/app/KnowledgeVault", "--profiles", "/app/profiles", "--host", "0.0.0.0", "--port", "8765"]
