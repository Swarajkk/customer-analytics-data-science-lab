FROM python:3.12-slim

WORKDIR /app
COPY requirements-api.txt pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements-api.txt && pip install --no-cache-dir -e .
COPY artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "churnlab.api:app", "--host", "0.0.0.0", "--port", "8000"]
