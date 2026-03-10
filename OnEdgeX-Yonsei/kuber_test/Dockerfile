FROM python:3.11-slim

WORKDIR /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl linux-perf procps \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

ENV PORT=8080
ENV TORCH_THREADS=2
EXPOSE 8080

# 여러 요청을 위해 gunicorn 사용
CMD ["gunicorn", "-b", "0.0.0.0:8080", "-w", "2", "app:app"]
