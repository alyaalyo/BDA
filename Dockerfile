FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt requirements-compose.txt .
RUN python -m pip install --no-cache-dir -r requirements-compose.txt

COPY pipeline.py publish_metrics.py config.json .
ENTRYPOINT ["python", "pipeline.py"]
