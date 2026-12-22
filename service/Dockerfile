FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 student
COPY alembic.ini .
COPY experiments/ experiments/
COPY service/ service/

USER student
EXPOSE 8000
CMD ["sh", "-ec", "alembic upgrade head && python -m service.seed && exec uvicorn service.main:app --no-access-log --host 0.0.0.0 --port 8000"]
