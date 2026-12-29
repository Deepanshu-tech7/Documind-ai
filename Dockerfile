FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/opt/models \
    API_URL=http://localhost:8000

WORKDIR /srv
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so startup needs no download.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

COPY app ./app
COPY ui.py eval.py ./
RUN useradd --create-home appuser && chown -R appuser /opt/models
USER appuser

EXPOSE 8000 8501
# Stop the container if either process exits.
CMD ["bash", "-c", "uvicorn app.main:app --host 0.0.0.0 --port 8000 & streamlit run ui.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true & wait -n; exit 1"]
