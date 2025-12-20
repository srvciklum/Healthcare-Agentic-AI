import sys
import importlib.util
from pathlib import Path

# 1) PATH SETUP
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_FILE = PROJECT_ROOT / "agentic_healthcare_guide.py"

# 2) Ensure project root is importable (so agent can import search_guidelines_qdrant etc.)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 3) Load agent module dynamically
spec = importlib.util.spec_from_file_location("agent_module", AGENT_FILE)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load the agent file at {AGENT_FILE}. Check the file path.")

agent_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(agent_module)

# 4) Extract tool implementations
workflow_step_extractor_tool_impl = agent_module.workflow_step_extractor_tool_impl
summarize_chunks_tool_impl = agent_module.summarize_chunks_tool_impl
medical_dose_calculator_tool_impl = agent_module.medical_dose_calculator_tool_impl


# -------------------------
# workflow_step_extractor_tool_impl tests
# -------------------------

def test_workflow_step_extractor_splits_sentences_into_steps():
    text = "Do ABC check. Take vitals. Establish IV access."
    out = workflow_step_extractor_tool_impl(text=text)

    assert "steps" in out
    assert isinstance(out["steps"], list)
    assert len(out["steps"]) >= 3
    assert out["steps"][0].startswith("Step 1:")
    assert "ABC" in out["steps"][0]


def test_workflow_step_extractor_handles_empty_text():
    out = workflow_step_extractor_tool_impl(text="")
    assert "steps" in out
    assert isinstance(out["steps"], list)
    # Current implementation returns empty steps for empty input
    assert len(out["steps"]) == 0


# -------------------------
# summarize_chunks_tool_impl tests
# -------------------------

def test_summarize_chunks_returns_no_content_message_when_empty():
    out = summarize_chunks_tool_impl(guidelines=[], max_chars=800)
    assert out["summary"].lower().startswith("no guideline content")


def test_summarize_chunks_truncates_by_max_chars():
    guidelines = [
        {
            "title": "Doc A",
            "section_title": "Section 1",
            "text": "A" * 2000,
        },
        {
            "title": "Doc B",
            "section_title": "Section 2",
            "text": "B" * 2000,
        },
    ]
    out = summarize_chunks_tool_impl(guidelines=guidelines, max_chars=300)
    assert "summary" in out
    assert isinstance(out["summary"], str)
    assert len(out["summary"]) <= 300  # must obey max_chars


def test_summarize_chunks_includes_title_and_section():
    guidelines = [
        {
            "title": "Stroke Protocol",
            "section_title": "Initial Assessment",
            "text": "Check airway breathing circulation.",
        }
    ]
    out = summarize_chunks_tool_impl(guidelines=guidelines, max_chars=800)
    s = out["summary"]
    assert "Stroke Protocol" in s
    assert "Initial Assessment" in s
    assert "airway" in s.lower()


# -------------------------
# medical_dose_calculator_tool_impl tests
# -------------------------

def test_medical_dose_calculator_extracts_weight_from_question():
    q = "For a 22 kg child with acute asthma, what salbutamol dose should be given?"
    out = medical_dose_calculator_tool_impl(question=q)

    assert "weight_kg" in out
    assert out["weight_kg"] == 22.0
    assert "dose_mg_capped" in out


def test_medical_dose_calculator_returns_warning_when_no_weight():
    q = "What is the salbutamol dose for pediatric asthma?"
    out = medical_dose_calculator_tool_impl(question=q)

    assert "warning" in out
    assert "unable to calculate" in out["warning"].lower()


def test_medical_dose_calculator_caps_max_dose():
    # With default mg_per_kg=0.15, 100kg => 15mg, should cap at 5mg
    out = medical_dose_calculator_tool_impl(question="100 kg child", weight_kg=100)

    assert out["raw_dose_mg"] >= 10
    assert out["dose_mg_capped"] == 5.0
