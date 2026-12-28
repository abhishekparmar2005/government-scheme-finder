"""Small evaluation harness.

    python -m app.evaluate --questions eval/questions.json
    python -m app.evaluate --questions eval/questions.json --no-llm   # retrieval metrics only

Each question in the JSON file looks like:
    {"question": "...", "expected_source": "pm kisan", "expected_keywords": ["2 hectares"], "answerable": true}

Metrics
  * retrieval_hit@k  - an expected source file/scheme appears among the top-k retrieved passages
  * keyword_recall   - share of expected keywords found in the generated answer (needs an LLM)
  * abstain_rate     - for answerable=false questions, how often the app correctly says "not found"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import get_settings
from .rag import RAGPipeline


def evaluate(questions: list[dict], pipeline: RAGPipeline, top_k: int | None = None, use_llm: bool = True) -> dict:
    rows = []
    for q in questions:
        question = q["question"]
        answerable = q.get("answerable", True)
        hits = pipeline.retrieve(question, top_k)
        row = {"question": question, "answerable": answerable}

        if answerable:
            expected = q.get("expected_source", "").lower()
            row["retrieval_hit"] = bool(expected) and any(
                expected in (h["metadata"]["source"] + " " + h["metadata"]["scheme"]).lower() for h in hits
            )
            keywords = q.get("expected_keywords", [])
            if use_llm and pipeline.llm is not None and keywords:
                answer = pipeline.ask(question, top_k).answer.lower()
                found = [k for k in keywords if k.lower() in answer]
                row["keyword_recall"] = len(found) / len(keywords)
        else:
            row["abstained"] = not pipeline.ask(question, top_k).grounded
        rows.append(row)

    answerable_rows = [r for r in rows if r["answerable"]]
    unanswerable_rows = [r for r in rows if not r["answerable"]]
    kw_rows = [r for r in answerable_rows if "keyword_recall" in r]

    def mean(values):
        values = list(values)
        return round(sum(values) / len(values), 3) if values else None

    summary = {
        "n_questions": len(rows),
        "retrieval_hit@k": mean(r["retrieval_hit"] for r in answerable_rows),
        "keyword_recall": mean(r["keyword_recall"] for r in kw_rows),
        "abstain_rate": mean(r["abstained"] for r in unanswerable_rows),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality.")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--no-llm", action="store_true", help="Skip answer generation (retrieval metrics only)")
    parser.add_argument("--out", default="eval/results.json")
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    pipeline = RAGPipeline(llm=None) if args.no_llm else RAGPipeline()
    report = evaluate(questions, pipeline, args.top_k, use_llm=not args.no_llm)

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"top_k={args.top_k or get_settings().top_k}  min_score={get_settings().min_score}")
    for key, value in report["summary"].items():
        print(f"  {key}: {value}")
    print(f"Per-question results saved to {args.out}")


if __name__ == "__main__":
    main()
