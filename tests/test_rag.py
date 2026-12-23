"""RAG over ESG reports. The LLM and the embedding model are always fake; CI installs neither."""

from itertools import pairwise
from pathlib import Path

import pytest
import yaml
from conftest import log_events

from triage import rag
from triage.policy import Policy
from triage.rag import (
    NOT_FOUND,
    Bm25,
    Chunk,
    RagConfig,
    SourcedAnswer,
    answer_from_chunks,
    chunk_pages,
    rrf,
    split_text,
)
from triage.skills import answer_from_reports

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path) -> RagConfig:
    return RagConfig.load(ROOT / "rag.yaml").model_copy(update={"index_dir": tmp_path / "index"})


def chunk(id: str, text: str, company: str = "ACME", page: int = 1) -> Chunk:
    return Chunk(id=id, report="r", company=company, page=page, section="Climate", text=text)


CHUNKS = [
    chunk("a", "Total Scope 1 emissions 14,110,741 t CO2e", "ČEZ, a. s.", 359),
    chunk("b", "Dividend policy and share price", "ČEZ, a. s.", 20),
    chunk("c", "Total energy consumption 610,700 MWh", "SAP SE", 142),
]


@pytest.fixture
def fake_llm(monkeypatch):
    """Make the LLM return a fixed SourcedAnswer; records the prompts it was given."""
    prompts: list[str] = []

    def set_answer(**fields):
        def ask(schema, instruction, text, system):
            prompts.append(text)
            return SourcedAnswer(**fields)

        monkeypatch.setattr(rag, "_ask_structured", ask)
        return prompts

    return set_answer


# --- chunking ---


def test_chunks_respect_size_and_overlap_and_lose_nothing():
    words = [f"w{i}" for i in range(500)]
    parts = split_text(" ".join(words), size=200, overlap=40)
    assert all(len(p) <= 200 for p in parts)
    assert set(words) <= set(" ".join(parts).split())
    for left, right in pairwise(parts):
        assert right[:20] in left  # neighbours share text


def test_text_without_spaces_still_terminates():
    parts = split_text("x" * 1000, size=100, overlap=99)
    assert parts[0] == "x" * 100 and all(len(p) <= 100 for p in parts)


def test_empty_page_gives_no_chunks():
    assert split_text(" \n ", 100, 10) == []


def test_chunks_carry_metadata_and_never_cross_a_page(cfg):
    pages = [(7, "Energy", "alpha " * 400), (8, "GHG", "beta " * 10)]
    chunks = chunk_pages({"id": "acme", "company": "ACME"}, pages, cfg)
    assert {(c.page, c.section) for c in chunks} == {(7, "Energy"), (8, "GHG")}
    assert not any("alpha" in c.text and "beta" in c.text for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.company == "ACME" for c in chunks)


def test_overlap_must_be_smaller_than_chunk(cfg):
    with pytest.raises(ValueError):
        RagConfig.model_validate({**cfg.model_dump(), "chunk_overlap": cfg.chunk_size})


def test_join_chunks_restores_the_page():
    text = "\n".join(f"row {i} {i * 1111:,}" for i in range(200))
    assert rag.join_chunks(split_text(text, size=300, overlap=50)) == text


# --- search ---


def test_rrf_scores_and_order():
    # b: 1/62 + 1/61 beats a: 1/61 alone and c: 1/62 alone
    assert rrf([["a", "b"], ["b", "c"]], k=60) == ["b", "a", "c"]


def test_rrf_with_one_ranking_keeps_its_order():
    assert rrf([["c", "a", "b"]], k=60) == ["c", "a", "b"]


def test_bm25_ignores_diacritics_and_returns_nothing_without_shared_words():
    bm25 = Bm25(CHUNKS)
    assert bm25.search("CEZ scope 1 emissions", 3)[0] == "a"
    assert bm25.search("zebra", 3) == []


def test_index_modes_with_fake_embeddings(cfg):
    pytest.importorskip("chromadb")  # optional dependency: runs locally, skipped in CI

    def embed(texts):  # the fake "meaning" is only: is it about energy?
        return [[1.0, 0.0] if "energy" in t.lower() else [0.0, 1.0] for t in texts]

    rag.build_index(cfg, CHUNKS, embed)
    index = rag.Index(cfg, embed)
    assert index.search("energy", "vector", 1)[0].id == "c"
    assert index.search("Scope 1 emissions", "bm25", 1)[0].id == "a"
    assert index.search("energy consumption", "hybrid", 1)[0] == CHUNKS[2]  # survives the round trip

    page = chunk_pages({"id": "p", "company": "P"}, [(1, "S", "energy heading " * 80 + "TOTAL 42")], cfg)
    rag.build_index(cfg, page, embed)
    index = rag.Index(cfg, embed)
    [source] = index.context([page[0], page[1]])  # two hits on one page -> one source with the full page
    assert "TOTAL 42" not in page[0].text and "TOTAL 42" in source.text
    assert rag.Index(cfg.model_copy(update={"context": "chunk"}), embed).context(page[:1]) == page[:1]
    with pytest.raises(rag.SkillError, match="other settings"):
        rag.Index(cfg.model_copy(update={"chunk_size": 500}), embed)


# --- answer ---


def test_citation_is_company_and_page_of_the_cited_source(fake_llm):
    prompts = fake_llm(answerable=True, answer="610,700 MWh.", sources=[3, 3])
    result = answer_from_chunks("SAP energy?", CHUNKS)
    assert [str(c) for c in result.citations] == ["[SAP SE, p. 142]"]
    assert "610,700" in prompts[0]


def test_empty_search_refuses_without_calling_the_llm():
    # conftest makes any real LLM call fail, so passing proves there was none
    result = answer_from_chunks("anything", [])
    assert (result.found, result.answer, result.citations) == (False, NOT_FOUND, [])


@pytest.mark.parametrize(
    "fields",
    [
        {"answerable": False, "answer": "maybe 5?", "sources": [1]},
        {"answerable": True, "answer": "5", "sources": []},
        {"answerable": True, "answer": "5", "sources": [0, 99]},  # sources that were never shown
    ],
)
def test_unsupported_answer_becomes_a_refusal(fake_llm, fields):
    fake_llm(**fields)
    result = answer_from_chunks("q", CHUNKS)
    assert not result.found and result.answer == NOT_FOUND


# --- skill in the agent ---


def test_skill_is_read_only_and_runs_without_confirmation(run_agent, registry, monkeypatch, fake_llm, sandbox):
    assert Policy().check(registry.get("answer_from_reports")) == "allow"
    fake_llm(answerable=True, answer="610,700 MWh.", sources=[3])
    monkeypatch.setattr(rag, "ask_reports", lambda q: answer_from_chunks(q, CHUNKS))
    _, asked = run_agent([[("answer_from_reports", {"question": "SAP energy?"})]])
    assert asked == []
    result = next(e for e in log_events(sandbox) if e["event"] == "result")
    assert "[SAP SE, p. 142]" in result["output"]


def test_missing_index_is_a_skill_error_not_a_crash(cfg, monkeypatch, tmp_path):
    path = tmp_path / "rag.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    monkeypatch.setattr(rag, "CONFIG_PATH", path)
    rag.get_index.cache_clear()
    with pytest.raises(rag.SkillError):  # no index locally, no chromadb in CI
        answer_from_reports("What were SAP's emissions?")


def test_missing_config_is_a_skill_error_not_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(rag, "CONFIG_PATH", tmp_path / "nowhere.yaml")
    rag.get_index.cache_clear()
    with pytest.raises(rag.SkillError, match="not configured"):
        answer_from_reports("What were SAP's emissions?")
