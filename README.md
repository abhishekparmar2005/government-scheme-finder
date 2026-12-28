# Government Scheme Finder

[Open the live app on Streamlit Community Cloud](https://government-scheme-finder-iap8vl45vsbcmldd7hltvt.streamlit.app/)

Ask about Indian government schemes in English, Hindi or Hinglish. The app searches 30 official PDFs covering 15 schemes and shows the document and page for each cited passage. It uses retrieval-augmented generation (RAG) with Gemini 3.1 Flash-Lite. Without a configured provider it shows retrieved passages.

Try asking “Who can open a Sukanya Samriddhi account?”, “अटल पेंशन योजना में कितनी पेंशन मिलती है?” or “Jan Dhan account mein minimum balance zaroori hai kya?”

## How it works

1. PyPDF extracts text page by page. The default splitter limits chunks to 800 characters with 120 characters of overlap.
2. Sentence Transformers encodes passages locally with [paraphrase-multilingual-MiniLM-L12-v2 on Hugging Face](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2). ChromaDB stores normalized vectors, filenames and page numbers.
3. The RAG pipeline embeds each question. Explicit scheme aliases narrow the search and comparisons interleave results. General questions use semantic search. The ranker favors matching concepts and units.
4. The app sends up to four passages to Gemini by default. It validates citation numbers, maps them back to the PDFs and suppresses sources for refusals. Streamlit displays the answer and expandable snippets.

The [source manifest](data/sources.csv) records URLs, dates and extraction status. The reviewed index contained 1,323 chunks from 16 English and 14 Hindi documents. Some Hindi characters, scanned tables and graphics are lost during extraction. Historical publications may omit newer rules. Confirm eligibility, amounts and deadlines with the issuing authority. Avoid entering personal identifiers. With Gemini enabled, the question and retrieved passages are sent to Google.

## Run locally

Use Python 3.11 and PowerShell. The first run downloads the embedding model.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -m app.ingest --if-empty
python -m uvicorn app.api:app --port 8000
~~~

In a second terminal in the same folder, run

~~~powershell
.\.venv\Scripts\Activate.ps1
$env:API_URL="http://127.0.0.1:8000"
python -m streamlit run ui/streamlit_app.py
~~~

Open [Streamlit](http://localhost:8501) or [FastAPI docs](http://localhost:8000/docs). The API exposes GET /health, GET /schemes and POST /ask. A sample request body is

~~~json
{"question":"What is the annual premium for PMSBY?", "top_k":4}
~~~

## Gemini configuration

For local runs, use the OpenAI-compatible provider in [the example configuration](.env.example). Set the following values and `LLM_API_KEY` in your local `.env` file. Keep the key out of Git and Docker images.

~~~dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.1-flash-lite
LLM_MAX_TOKENS=1024
~~~

## Streamlit Community Cloud

The hosted app starts from `ui/streamlit_app.py` on the `main` branch. The deployment check confirmed startup only.

To deploy a copy, select the repository, branch and entrypoint in Community Cloud. Choose Python 3.11 and enter the Gemini settings above plus `LLM_API_KEY` in **Advanced settings → Secrets**. Use quoted TOML strings for the provider, model, URL and key. Leave `API_URL` unset so Streamlit runs the pipeline directly.

The first question initializes the cached pipeline. If ChromaDB is empty, the app indexes the PDFs before answering. Later questions reuse the index. A fresh instance may need to repeat indexing.

## Local Docker

The image built and ran locally. Streamlit and FastAPI both passed their health checks. The API reported 30 documents and 1,323 chunks. With generation disabled, a PMSBY premium question returned passages from page 3 of `pmsby_overview_en.pdf`.

~~~powershell
docker build -t government-scheme-finder:local .
docker run --rm --env-file .env -p 7860:7860 -p 8000:8000 government-scheme-finder:local
~~~

Open [the Docker UI](http://localhost:7860). The container uses CPU PyTorch, caches the model at build time and runs as UID 1000. Startup indexes the PDFs if the database is empty. Streamlit listens on port 7860 and calls FastAPI on port 8000. For local persistence, use `docker compose up --build`. After replacing PDFs, rebuild the local index with `python -m app.ingest --reset`, which clears the old collection.

## Evaluation

Run python -m pytest -q for deterministic tests. The recorded suite passed 45 tests. No live evaluation is required to run the app.

| Evaluation | Strict pass | Partial | Fail |
|---|---:|---:|---:|
| Baseline development questions | 15/40 | 15/40 | 10/40 |
| Final development questions | 35/40 | 5/40 | 0/40 |
| Separate holdout | 6/10 | 2/10 | 2/10 |

The development set informed tuning. The small holdout exposed gaps in retrieval and citation support. RAGAS 0.4.4 evaluated 33 grounded final answers with Gemini as judge and local embeddings. Mean faithfulness was 0.9623 and answer correctness was 0.6137. These judge scores measure different properties from manual pass rates.

See the [evaluation report](eval/results/evaluation_report.md) and [per-question scores](eval/results/ragas_metrics.json). Optional live evaluation uses the Gemini quota. RAGAS is separate from runtime requirements.

The [MIT license](LICENSE) covers the project code. Government documents retain their original source terms.
