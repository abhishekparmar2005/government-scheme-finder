"""Sequential, resumable local FastAPI benchmark. No external tracing."""
import argparse
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", OTEL_SDK_DISABLED="true",
                  RAGAS_DO_NOT_TRACK="true", HF_HUB_DISABLE_PROGRESS_BARS="1")
logging.disable(logging.CRITICAL)

import requests
import uvicorn
from app.api import app, get_pipeline
from app.config import get_settings

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"


def save(path, rows):
    text = json.dumps(rows, ensure_ascii=False, indent=2)
    if re.search(r"AIza[\w-]{30,}|sk-[\w-]{20,}|Bearer\s+\S+", text, re.I):
        raise ValueError("Sensitive output suppressed")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["baseline", "final", "holdout"])
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--interval", type=float, default=6.5)
    args = parser.parse_args()
    settings = get_settings()
    if (settings.llm_provider != "openai" or settings.llm_base_url.rstrip("/") !=
            "https://generativelanguage.googleapis.com/v1beta/openai" or
            settings.llm_model != "gemini-3.1-flash-lite" or settings.embedding_backend != "sentence-transformers"):
        raise RuntimeError("Unexpected configuration")
    pipeline = get_pipeline()
    if pipeline.llm is None:
        raise RuntimeError("Gemini unavailable")
    pipeline.llm.client = pipeline.llm.client.with_options(max_retries=0, timeout=75)
    pipeline.llm.client._client.follow_redirects = False
    dataset = "holdout" if args.stage == "holdout" else "evaluation"
    questions = json.loads((ROOT / "datasets" / (dataset + "_questions.json")).read_text(encoding="utf8"))
    path = RESULTS / (args.stage + "_contexts.json")
    rows = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    original_retrieve = pipeline.retrieve
    original_generate = pipeline.llm.generate

    def retrieve(*params, **kwargs):
        row["hits"] = original_retrieve(*params, **kwargs)
        return row["hits"]

    def generate(*params, **kwargs):
        row["attempts"] += 1
        row["mode"] = "Gemini"
        try:
            return original_generate(*params, **kwargs)
        except Exception as exc:
            code = getattr(exc, "status_code", None)
            row["errors"].append(code or type(exc).__name__)
            if code == 429:
                body = str(getattr(exc, "body", ""))
                row["daily"] = bool(re.search("perday|per.day|daily|limit: 0", body, re.I))
                delay = exc.response.headers.get("retry-after", "")
                match = re.search(r"retry(?:Delay.{1,6}| in )([\d.]+)", body, re.I)
                row["wait"] = float(delay) if delay.isdigit() else float(match[1]) + 1 if match else 60
            raise

    pipeline.retrieve = retrieve
    pipeline.llm.generate = generate
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=18761, log_config=None, access_log=False))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("Local server unavailable")
        time.sleep(.1)
    local = requests.Session()
    local.trust_env = False
    url = "http://127.0.0.1:18761"
    info = local.get(url + "/schemes", timeout=20).json()
    print("documents", len(info["documents"]), "chunks", info["total_chunks"], flush=True)
    next_call = 0
    try:
        for item in questions:
            key = item["id"]
            if rows.get(key, {}).get("response"):
                continue
            row = rows.setdefault(key, dict(**item, errors=[], attempts=0, hits=[], seconds=0))
            if row.get("http") and not row.get("response"):
                row.setdefault("previous_http_attempts", []).append(
                    {"http": row["http"], "seconds": row["seconds"], "error": row["errors"][-1]})
            for retry in range(args.retries + 1):
                time.sleep(max(0, next_call - time.monotonic()))
                row.update(mode="local guardrail", daily=False, wait=0)
                start = time.monotonic()
                resp = local.post(url + "/ask", json={"question": item["question"]}, timeout=120)
                row["seconds"] = round(time.monotonic() - start, 3)
                row["http"] = resp.status_code
                if resp.ok:
                    row["response"] = resp.json()
                    if row["mode"] != "Gemini" and row["response"]["grounded"]:
                        row["mode"] = "extractive fallback"
                elif row["mode"] != "Gemini":
                    row["errors"].append(resp.status_code)
                save(path, rows)
                print(key, row["mode"], row["http"], row["errors"], row["seconds"], flush=True)
                next_call = start + args.interval
                if resp.ok:
                    break
                if row["errors"][-1] != 429:
                    if row["errors"][-1] in (400, 401, 403, 404, "APIConnectionError"):
                        return
                    break
                if row["daily"] or retry >= args.retries or row["wait"] > 180:
                    return
                row.setdefault("previous_http_attempts", []).append(
                    {"http": row["http"], "seconds": row["seconds"], "error": 429})
                next_call = time.monotonic() + max(10 * 2**retry, row["wait"])
    finally:
        server.should_exit = True
        thread.join(5)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        raise SystemExit("Stopped safely: " + type(error).__name__) from None
