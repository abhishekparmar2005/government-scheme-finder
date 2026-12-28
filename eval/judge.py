"""Optional local RAGAS evaluation. Run after the live benchmark."""
import argparse
import asyncio
import hashlib
import inspect
import json
import math
import re
import statistics
import time

import logging
import os
import sys
import warnings
from pathlib import Path
sys.path.insert(0, str(Path(sys.prefix) / 'evaluation'))
os.environ.update(RAGAS_DO_NOT_TRACK='true',LANGCHAIN_TRACING_V2='false',LANGSMITH_TRACING='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',OTEL_SDK_DISABLED='true',INSTRUCTOR_TELEMETRY_OPT_OUT='true')
logging.disable(logging.CRITICAL)
warnings.filterwarnings('ignore')
import ragas
from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall, AnswerCorrectness
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.embeddings.base import BaseRagasEmbedding

from openai import APIError, APITimeoutError, InternalServerError, RateLimitError
from app.config import get_settings
from app.embeddings import get_embedder
from app.llm import get_llm
from eval.live import RESULTS, ROOT, save


class LocalEmbedding(BaseRagasEmbedding):
    def embed_text(self, text, **kwargs):
        return get_embedder().embed([text])[0]

    async def aembed_text(self, text, **kwargs):
        return self.embed_text(text)


class Judge(InstructorBaseRagasLLM):
    def __init__(self, args, state):
        self.args = args
        self.state = state
        self.next_call = 0
        self.provider = get_llm()
        self.provider.client = self.provider.client.with_options(max_retries=0, timeout=90)
        self.provider.client._client.follow_redirects = False
        self.cache_path = Path(sys.prefix) / 'judge_cache.json'
        self.cache = json.loads(self.cache_path.read_text(encoding="utf8")) if self.cache_path.exists() else {}

    async def agenerate(self, prompt, response_model):
        return self.generate(prompt, response_model)

    def generate(self, prompt, response_model):
        schema = json.dumps(response_model.model_json_schema())
        key = hashlib.sha256((self.provider.model + prompt + schema).encode()).hexdigest()
        if key in self.cache:
            return response_model.model_validate(self.cache[key])
        for retry in range(self.args.retries + 1):
            time.sleep(max(0, self.next_call - time.monotonic()))
            self.next_call = time.monotonic() + self.args.interval
            self.state["requests"] += 1
            try:
                reply = self.provider.client.chat.completions.create(
                    model=self.provider.model, temperature=0, max_tokens=4096,
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": "Return only JSON matching this schema: " + schema},
                              {"role": "user", "content": prompt}])
                break
            except (APITimeoutError, InternalServerError) as exc:
                state = self.state.setdefault("transient_errors", [])
                state.append(type(exc).__name__)
                if retry >= self.args.retries:
                    raise
                self.next_call = time.monotonic() + 30 * 2**retry
            except RateLimitError as exc:
                self.state["rate_limits"] += 1
                body = str(exc.body)
                delay = exc.response.headers.get("retry-after", "")
                match = re.search(r"retry(?:Delay.{1,6}| in )([\d.]+)", body, re.I)
                wait = float(delay) if delay.isdigit() else float(match[1]) + 1 if match else 60
                if retry >= self.args.retries or wait > 180 or re.search("perday|per.day|daily|limit: 0", body, re.I):
                    raise
                self.next_call = time.monotonic() + max(10 * 2**retry, wait)
        result = response_model.model_validate_json(reply.choices[0].message.content)
        self.cache[key] = result.model_dump(mode="json")
        save(self.cache_path, self.cache)
        return result


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--interval", type=float, default=6.5)
    args = parser.parse_args()
    s = get_settings()
    if (s.llm_provider != "openai" or s.llm_base_url.rstrip("/") != "https://generativelanguage.googleapis.com/v1beta/openai"
            or s.llm_model != "gemini-3.1-flash-lite" or s.embedding_backend != "sentence-transformers"):
        raise RuntimeError("Unexpected configuration")
    path = RESULTS / "ragas_metrics.json"
    state = json.loads(path.read_text()) if path.exists() else dict(version=ragas.__version__, scores={}, errors={},
                                                                requests=0, rate_limits=0, summary={})
    judge = Judge(args, state)
    emb = LocalEmbedding()
    metrics = [Faithfulness(judge), AnswerRelevancy(judge, emb, strictness=1), ContextPrecision(judge),
               ContextRecall(judge), AnswerCorrectness(judge, emb)]
    refs = json.loads((ROOT / "datasets/reference_answers.json").read_text(encoding="utf8"))
    data = json.loads((RESULTS / "final_contexts.json").read_text(encoding="utf8"))
    for k, row in data.items():
        if int(k) > 34 or row.get("mode") != "Gemini" or not row.get("response", {}).get("grounded"):
            continue
        sample = dict(user_input=row["question"], response=row["response"]["answer"],
                      retrieved_contexts=[h["text"] for h in row["hits"]], reference=refs[k]["reference"])
        for metric in metrics:
            name = metric.name
            scores = state["scores"].setdefault(name, {})
            if k in scores:
                continue
            try:
                keys = inspect.signature(metric.ascore).parameters
                value = float((await metric.ascore(**{key: sample[key] for key in keys})).value)
                if not math.isfinite(value):
                    raise ValueError("Undefined metric")
                scores[k] = value
                state["errors"].pop(k + "/" + name, None)
            except Exception as exc:
                state["errors"][k + "/" + name] = type(exc).__name__
                if isinstance(exc, APIError):
                    print("Stopped", type(exc).__name__, getattr(exc, "status_code", None), flush=True)
                    return
            finally:
                state["summary"][name] = dict(count=len(scores), mean=statistics.mean(scores.values()) if scores else None)
                save(path, state)
        print(k, state["requests"], len(state["errors"]), flush=True)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as exc:
        raise SystemExit("Stopped safely: " + type(exc).__name__) from None
