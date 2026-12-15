# Vantara Customer Intelligence — API + Dashboard
FROM python:3.11-slim

WORKDIR /app

# System deps for scipy / lightgbm / shap
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY . .

# Expose API (8000) and dashboard (8501)
EXPOSE 8000 8501

# Default command: run the FastAPI service; override with `docker-compose`
# to also launch the Streamlit dashboard.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]