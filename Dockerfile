FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY firstline ./firstline
RUN pip install --no-cache-dir .

ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn firstline.app:app --host 0.0.0.0 --port ${PORT}"]
