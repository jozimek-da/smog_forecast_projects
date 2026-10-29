FROM python:3.12-slim

# libgomp jest wymagany przez LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY app ./app

ENV SMOG_DATA_DIR=/app/data SMOG_MODELS_DIR=/app/models
EXPOSE 8000 8501
CMD ["streamlit", "run", "app/dashboard.py", "--server.address=0.0.0.0"]
