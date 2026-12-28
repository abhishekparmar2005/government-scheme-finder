#!/usr/bin/env bash
set -e

python -m app.ingest --if-empty

# FastAPI backend (port 8000) + Streamlit UI (port 7860, which Hugging Face Spaces expects)
uvicorn app.api:app --host 0.0.0.0 --port 8000 &
export API_URL="http://localhost:8000"
exec streamlit run ui/streamlit_app.py --server.port "${PORT:-7860}" --server.address 0.0.0.0 --server.headless true
