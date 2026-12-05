FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8082

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py pengingat.mp3 ./
COPY static ./static
COPY output/artifacts/model_14_fitur.pkl ./output/artifacts/model_14_fitur.pkl

EXPOSE 8082

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8082"]

