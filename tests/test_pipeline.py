from pathlib import Path

from app.embeddings import HashingEmbedder
from app.ingest import ingest, iter_files
from app.rag import NOT_FOUND, RAGPipeline, detect_language, named_schemes, rank_passages
from app.vectorstore import VectorStore
from app.evaluate import evaluate

import json

EXAMPLE_QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.example.json"


def test_production_folder_excludes_documentation(tmp_path):
    folder = tmp_path / "pdfs"
    folder.mkdir()
    for name in ("README.md", "notes.md", "instructions.txt", "scheme.PDF"):
        (folder / name).touch()
    assert iter_files(folder) == [folder / "scheme.PDF"]


def test_detect_language():
    assert detect_language("Who is eligible?") == "en"
    assert detect_language("छात्रवृत्ति के लिए कौन पात्र है?") == "hi"


def test_scheme_aliases_and_general_questions():
    for name in ("PM-KISAN", "पीएम किसान", "Kisan Samman Nidhi"):
        assert named_schemes(name) == ["pm_kisan"]
    assert named_schemes("प्रधानमंत्री उज्ज्वला योजना") == ["pm_ujjwala"]
    assert named_schemes("Ujwala yojana mein kya milta hai?") == ["pm_ujjwala"]
    assert named_schemes("किसान के लिए कौन सी योजना है?") == []
    assert named_schemes("Which schemes make me happy?") == []


def test_rank_passages_matches_across_languages():
    overview = {"score": 0.65, "text": "Programme overview"}
    details = {"score": 0.60, "text": "Annual premium per member"}
    assert rank_passages("वार्षिक प्रीमियम कितना है?", [overview, details])[0] == details
    assert details["score"] == 0.60


def test_scheme_filter_and_comparison(indexed):
    names = ["pm_kisan_demo.pdf", "pm_ujjwala_demo.pdf"]
    text = "PM Kisan and Ujjwala"
    indexed.store.add(
        ids=names, texts=[text, text], embeddings=indexed.embedder.embed([text, text]),
        metadatas=[{"source": name, "scheme": name, "page": 1} for name in names],
    )
    hits = indexed.retrieve("PM Kisan")
    assert [h["metadata"]["source"] for h in hits] == names[:1]
    assert [h["metadata"]["source"] for h in indexed.retrieve(text, 2)] == names


def test_english_question_retrieves_right_document(indexed):
    answer = indexed.ask("Who is eligible for the Demo Farmer Support Scheme?")
    assert answer.grounded
    assert answer.sources[0].source == "demo_farmer_support_scheme.txt"
    assert "2 hectares" in answer.answer


def test_hindi_question_retrieves_hindi_document(indexed):
    answer = indexed.ask("छात्रवृत्ति के लिए कौन पात्र है?")
    assert answer.grounded
    assert answer.language == "hi"
    assert answer.sources[0].source == "demo_scholarship_hindi.txt"


def test_out_of_scope_question_abstains(indexed):
    answer = indexed.ask("What is the weather in Delhi today?")
    assert not answer.grounded
    assert answer.answer == NOT_FOUND["en"]
    assert answer.sources == []


def test_llm_prompt_contains_context_and_language(indexed):
    class FakeLLM:
        def generate(self, system, user):
            self.system, self.user = system, user
            return "stub answer [1]"

    fake = FakeLLM()
    pipeline = RAGPipeline(settings=indexed.settings, embedder=indexed.embedder, store=indexed.store, llm=fake)
    answer = pipeline.ask("छात्रवृत्ति के लिए कौन पात्र है?")
    assert answer.answer == "stub answer [1]"
    assert "[1]" in fake.user and "2 लाख" in fake.user
    assert "Answer in Hindi" in fake.user
    assert "ONLY using the numbered context" in fake.system


def test_reingest_is_idempotent(settings, tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.txt").write_text("Alpha scheme gives help to farmers.", encoding="utf-8")
    store = VectorStore(settings.chroma_dir, settings.collection)
    for _ in range(2):
        ingest(settings=settings, embedder=HashingEmbedder(), store=store, data_dir=tmp_path / "docs")
    assert store.count() == 1


def test_pdf_ingestion_keeps_page_numbers(settings, tmp_path):
    from reportlab.pdfgen import canvas

    docs = tmp_path / "docs"
    docs.mkdir()
    c = canvas.Canvas(str(docs / "Test_Scheme.pdf"))
    c.drawString(72, 750, "Page one talks about registration.")
    c.showPage()
    c.drawString(72, 750, "Page two lists the pension amount and eligibility.")
    c.save()

    store = VectorStore(settings.chroma_dir, settings.collection)
    result = ingest(settings=settings, embedder=HashingEmbedder(), store=store, data_dir=docs)
    assert result["chunks"] == 2
    pipeline = RAGPipeline(settings=settings, embedder=HashingEmbedder(), store=store, llm=None)
    answer = pipeline.ask("pension amount eligibility")
    assert answer.sources[0].page == 2
    assert answer.sources[0].scheme == "Test Scheme"


def test_evaluation_harness_runs(indexed):
    questions = json.loads(EXAMPLE_QUESTIONS.read_text(encoding="utf-8"))
    report = evaluate(questions, indexed, use_llm=False)
    assert report["summary"]["retrieval_hit@k"] == 1.0
    assert report["summary"]["abstain_rate"] == 1.0


def test_openai_compatible_provider(settings, monkeypatch):
    import dataclasses
    import pytest
    from app.llm import OpenAICompatibleLLM, get_llm

    cfg = dataclasses.replace(settings, llm_provider="openai", llm_model="some-free-model",
                              llm_base_url="https://example.invalid/v1")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert get_llm(cfg) is None

    monkeypatch.setenv("LLM_API_KEY", "test-key")
    llm = get_llm(cfg)
    assert isinstance(llm, OpenAICompatibleLLM)

    class _Msg:
        content = " stub reply "
    class _Choice:
        message = _Msg()
    class _Resp:
        choices = [_Choice()]
    captured = {}
    def fake_create(**kwargs):
        captured.update(kwargs)
        return _Resp()
    monkeypatch.setattr(llm.client.chat.completions, "create", fake_create)
    assert llm.generate("sys", "user") == "stub reply"
    assert captured["model"] == "some-free-model"
    assert captured["messages"][0] == {"role": "system", "content": "sys"}

    with pytest.raises(ValueError):
        get_llm(dataclasses.replace(cfg, llm_model="claude-sonnet-5-5"))
