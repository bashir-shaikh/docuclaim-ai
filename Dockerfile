FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY static ./static
COPY docs ./docs
COPY scripts ./scripts
ENV DOCUCLAIM_DATA_DIR=/app/data \
    DOCUCLAIM_OCR_THREADS=2
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
