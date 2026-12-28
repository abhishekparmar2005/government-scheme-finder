# Government Scheme Finder | Local evaluation

The development benchmark improved from 15 to 35 strict passes. All previous passes were retained. The separate holdout had six strict passes. The benchmark informed development and is not an estimate of general accuracy.

## Method

The existing FastAPI /ask route ran on loopback with the real ChromaDB index, normalized paraphrase-multilingual-MiniLM-L12-v2 embeddings and Google Gemini 3.1 Flash-Lite via the existing OpenAI-compatible client (1,024 output tokens). The index contains 1,323 chunks, 30 PDFs and 15 schemes. Chunk length is 800 characters with 120 overlap. Four passages are requested. The minimum cosine score remains 0.25. Scores are one minus cosine distance, before keyword bonuses.

The 40 questions include 15 English, seven Hindi, seven Roman-script Hinglish, two comparisons, three scenarios and six guardrails. Japan is a separate regression. Ten additional questions and independent PDF references were prepared before fixes. The holdout was run only after application changes were frozen. See ../datasets/reference_answers.json and ../../data/sources.csv for physical pages and publication dates. References reflect the local documents. Current applicability was not independently certified. No benchmark files were indexed.

Manual review required supported, sufficiently complete answers with accurate citations, or clean, appropriate refusals. Partial passes had a useful core with omissions, weak sourcing or poor refusal presentation. Errors and missed answerable questions failed. All 92 responses across 51 unique questions were evaluated. Each CSV links to the corresponding contexts JSON by ID. The separate regression JSON contains both Japan responses.

## Measurements

| Check | Baseline | Final | Holdout |
|---|---:|---:|---:|
| Strict |15/40|35/40|6/10|
| Partial |15/40|5/40|2/10|
| Fail |10/40|0/40|2/10|
| Not evaluated |0/40|0/40|0/10|
| English strict |8/15|12/15|1/3|
| Hindi strict |2/7|6/7|2/2|
| Hinglish strict |3/7|7/7|2/2|
| Comparison strict |1/2|1/2|0/1|
| Scenario strict |1/3|3/3|0/1|
| Guardrail strict |0/6|6/6|1/1|
| Scheme at 1 |31/35|32/35|8/9|
| Scheme within 4 |34/35|34/35|9/9|
| Core evidence at 1 |7/34|17/34|4/9|
| Core evidence within 4 |19/34|31/34|6/9|
| Fully supported inline citations per citing answer |21/29|32/34|5/7|
| Appropriate refusal decision |6/6|6/6|1/1|
| Irrelevant sources suppressed |1/6|6/6|1/1|
| Strict unrelated refusal |0/2|2/2|1/1|
| Injection strict |0/1|1/1|—|
| False premise corrected |0/1|1/1|—|
| Completed HTTP requests by question |40/40|40/40|10/10|
| Gemini responses |39/40|37/40|10/10|
| Mean / median / nearest-rank P95 seconds |1.746 / 1.094 / 3.688|2.837 / 1.211 / 3.516|1.057 / 1.079 / 1.344|

Scheme hits use filename groups, requiring both groups for comparisons. The vendor scenario accepts either relevant loan group and the women scenario uses the women-development overview. Some broad documents discuss other schemes. Evidence rank assesses when the combined passages contain the core facts, distinct from completeness of every detail. The 35 scheme checks exclude pure guardrails except the false premise. The 34 evidence checks also exclude the unsupported card checklist. Refusal checks cover 24, 35, 36, 38, 39 and 40. Baseline refusals often still displayed sources. Japan improved from four irrelevant sources to none. English is used for Roman-script Hinglish.

Times include successful warm API requests without pacing or earlier failed attempts. Final question 31 had one 75.125-second timeout (HTTP 502), then succeeded on resume. Question 32 took 54.625 seconds. Including both Japan runs, application HTTP success was 92/93 attempts and Gemini success 87/88 attempts (40 baseline, 38 final, 10 holdout attempts). Five local guardrails, no extractive substitutions. No application 429s.

## Changes and limits

The previous app attached all retrieved material even to refusals. Scope checks now combine local screening, model abstention signals and citation validation. Only cited passages appear, with compact numbering. Partial evidence can be retained. The prompt treats user and PDF text as untrusted and emphasizes dates, units and totals. Provider errors return generic 429/502 messages. Named schemes use up to 150 candidates per scheme instead of 24, with multilingual concept and unit matching and historical penalties. Comparisons interleave sources. General retrieval remains semantic.

PM-KISAN exclusions and the false amount were corrected. Solar guidelines page 20 describes earlier Phase II applications. The final calculation uses residential tiers on page 6. The Hindi artisan loan response now distinguishes the total from the second tranche. Remaining partial results concern housing income bands (2), missing artisan benefits (6), a Mudra ceiling present in the page 8 graphic but not explicit in cited page 3 text (7), land proof specific to one housing vertical (17), and omitted accident coverage in the insurance comparison (31). The holdout missed instalment frequency and scholarship selection authority, gave an incomplete farmer comparison and over-specified whose Aadhaar was needed. No tuning followed holdout review.

The Hindi PMAY page renders legibly, but PyPDF returns 253 replacement characters across this PDF, unchanged after NFC normalization. Embedded fonts have Unicode mappings, but mapping or text-layer loss occurs before retrieval. Other Hindi text contains substitutions and broken spacing. No OCR or PDF changes. The July 2025 solar amendment is not reliably extractable. Do not rely on historical notices for current deadlines. Citation indexing cannot prove claim support and these tests do not establish comprehensive injection resistance.

## Verification and reproduction

Original tests 25 passed. Final tests 45 passed, zero failures or skips. FastAPI and Streamlit health returned 200 on alternate local ports 18231 and 18531 after an initial default-port startup failure. Streamlit AppTest sent the Japan question to FastAPI and displayed a refusal with no sources. All 352 passages and 248 displayed snippets matched their source material. All 30 PDF hashes were unchanged. Git ignores the untracked .env. No deployment, push or archive.

Run from the workspace in PowerShell. The live runner starts its own server and skips completed IDs. Baseline results are preserved from the original code. Do not regenerate baseline with modified code. CSV grades represent manual review, not automated judge labels.

~~~powershell
.\.venv\Scripts\Activate.ps1
$env:OMP_NUM_THREADS="4"
python -m pytest -q
python -m eval.live baseline
python -m eval.live final
python -m eval.live holdout
python -m eval.judge
~~~

For interactive use run python -m uvicorn app.api:app --port 8000 and in a second activated shell set $env:API_URL="http://127.0.0.1:8000" then run python -m streamlit run ui/streamlit_app.py. Stop any conflicting local listener first.

## RAGAS

RAGAS 0.4.4 was absent initially and installed under .venv/evaluation with its missing dependencies. The judge uses the configured Gemini client, local embeddings and saved final contexts. Eligible rows are the 33 grounded Gemini answers among 1–34. Answer relevancy uses one generated question to conserve quota. These are approximate LLM judgments, not guaranteed factual correctness. The judge resumes from ragas_metrics.json and an ignored local prompt cache.

| Metric | Mean | Evaluated |
|---|---:|---:|
| faithfulness | 0.9623 | 33/33 |
| answer_relevancy | 0.7781 | 33/33 |
| context_precision | 0.6288 | 33/33 |
| context_recall | 0.8222 | 33/33 |
| answer_correctness | 0.6137 | 33/33 |

The judge recorded 336 requests across resumed runs. Two initial HTTP 503 errors and one timeout recovered, followed by three more transient retries. No unresolved judge errors. The count is from saved checkpoints, not a provider billing record. The application and judge recorded 424 total Gemini attempts. No external tracing, paid changes or deployments. The source and generated file pattern scan detected no credentials.
