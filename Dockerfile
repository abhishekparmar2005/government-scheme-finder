FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    OMP_NUM_THREADS=2

WORKDIR /app

# CPU-only PyTorch keeps the image much smaller than the default CUDA build
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt && pip check

# Download the multilingual embedding model at build time so start-up is fast
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user && chown -R user:user /app
USER user
COPY --chown=user:user app/ app/
COPY --chown=user:user ui/ ui/
COPY --chown=user:user data/pdfs/*.pdf data/pdfs/
COPY --chown=user:user start.sh .
ENV HF_HUB_OFFLINE=1

EXPOSE 7860 8000
CMD ["bash", "start.sh"]
