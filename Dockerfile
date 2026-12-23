FROM python:3.12-slim

WORKDIR /app

# Only what the agent needs at runtime. .env is never copied:
# the API key is passed with `docker run -e ANTHROPIC_API_KEY` at run time.
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY skills.yaml rag.yaml ./
COPY data ./data

ENTRYPOINT ["python", "-m", "triage"]
