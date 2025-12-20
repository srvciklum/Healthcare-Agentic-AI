import sys
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


# 1) PATH SETUP
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_FILE = PROJECT_ROOT / "agentic_healthcare_guide.py"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

spec = importlib.util.spec_from_file_location("agent_module", AGENT_FILE)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load agent file at {AGENT_FILE}")

agent_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_module)


# 2) Extract tool functions
search_guidelines_tool_impl = agent_module.search_guidelines_tool_impl
safety_reflection_tool_impl = agent_module.safety_reflection_tool_impl
audit_log_tool_impl = agent_module.audit_log_tool_impl


# -------------------------
# search_guidelines_tool_impl (mock vector DB)
# -------------------------

def test_search_guidelines_returns_results_when_searcher_ok(monkeypatch):
    class FakeSearcher:
        def search_guidelines(self, query, filters, top_k, score_threshold):
            return [
                {"score": 0.9, "doc_id": "DOC_X", "title": "Test", "section_title": "S1", "text": "hello"}
            ]

    monkeypatch.setattr(agent_module, "searcher", FakeSearcher())

    out = search_guidelines_tool_impl(query="test query", department="General Medicine", top_k=3)

    assert out["query"] == "test query"
    assert out["department"] == "General Medicine"
    assert isinstance(out["results"], list)
    assert len(out["results"]) == 1
    assert out["results"][0]["doc_id"] == "DOC_X"


def test_search_guidelines_returns_empty_when_searcher_none(monkeypatch):
    monkeypatch.setattr(agent_module, "searcher", None)

    out = search_guidelines_tool_impl(query="anything", department="General Medicine", top_k=3)

    assert out["results"] == []
    assert "warning" in out  # vector_db_unavailable


def test_search_guidelines_returns_empty_on_exception(monkeypatch):
    class BadSearcher:
        def search_guidelines(self, query, filters, top_k, score_threshold):
            raise RuntimeError("boom")

    monkeypatch.setattr(agent_module, "searcher", BadSearcher())

    out = search_guidelines_tool_impl(query="test", department="General Medicine", top_k=3)

    assert out["results"] == []
    assert out.get("error") == "vector_db_search_failed"


# -------------------------
# safety_reflection_tool_impl (mock OpenAI)
# -------------------------

def test_safety_reflection_returns_final_answer(monkeypatch):
    # Fake OpenAI response object: resp.choices[0].message.content
    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="REFINED ANSWER"))]
    )

    class FakeChatCompletions:
        def create(self, **kwargs):
            return fake_resp

    class FakeChat:
        completions = FakeChatCompletions()

    class FakeClient:
        chat = FakeChat()

    monkeypatch.setattr(agent_module, "client", FakeClient())

    out = safety_reflection_tool_impl(
        question="Q",
        guideline_summary="Summary",
        draft_answer="Draft",
    )

    assert out["final_answer"] == "REFINED ANSWER"


# -------------------------
# audit_log_tool_impl (capture console output)
# -------------------------

def test_audit_log_tool_returns_true():
    out = audit_log_tool_impl(
        question="Test question",
        tools_used=["route_classifier_tool", "search_guidelines_tool"],
        final_answer_preview="Hello world",
    )
    assert out["logged"] is True
