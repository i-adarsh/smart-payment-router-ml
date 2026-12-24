FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app
RUN addgroup --system app && adduser --system --ingroup app app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY tests ./tests
RUN mkdir -p /app/artifacts /app/reports && chown -R app:app /app

USER app
# Run training once during container startup or mount pre-trained artifacts.
EXPOSE 8080
CMD ["uvicorn", "smart_router.serve:app", "--host", "127.0.0.1", "--port", "8080"]
