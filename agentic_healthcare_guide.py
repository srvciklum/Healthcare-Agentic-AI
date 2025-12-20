import os
import json
import re
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI
from search_guidelines_qdrant import QdrantGuidelineSearcher

# ----------------- LOGGING -----------------
logger = logging.getLogger("healthcare_agent")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


# ----------------- SETTINGS (ENV VARS) -----------------

@dataclass(frozen=True)
class Settings:
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_api_version: str
    azure_openai_deployment: str

    # behavior knobs
    openai_temperature: float = 0.2
    search_score_threshold: float = 0.3
    default_top_k: int = 3


def _require_env(name: str) -> str:
    val = os.getenv(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def load_settings() -> Settings:
    return Settings(
        azure_openai_endpoint=_require_env("AZURE_OPENAI_ENDPOINT"),
        azure_openai_api_key=_require_env("AZURE_OPENAI_API_KEY"),
        azure_openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview").strip(),
        azure_openai_deployment=_require_env("AZURE_OPENAI_DEPLOYMENT"),
        openai_temperature=float(os.getenv("OPENAI_TEMPERATURE", "0.2")),
        search_score_threshold=float(os.getenv("QDRANT_SCORE_THRESHOLD", "0.3")),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "3")),
    )

from dotenv import load_dotenv
load_dotenv()

SETTINGS = load_settings()


# ----------------- CLIENTS -----------------

def create_openai_client(settings: Settings) -> OpenAI:
    return OpenAI(
        api_key=settings.azure_openai_api_key,
        base_url=f"{settings.azure_openai_endpoint}/openai/deployments/{settings.azure_openai_deployment}",
        default_query={"api-version": settings.azure_openai_api_version},
    )


client = create_openai_client(SETTINGS)

# Qdrant searcher init can also fail (bad env/config). Wrap it.
try:
    searcher = QdrantGuidelineSearcher()
except Exception as e:
    logger.exception("Failed to initialize QdrantGuidelineSearcher: %s", e)
    searcher = None  # fallback: searches will return empty results


# ----------------- TOOL IMPLEMENTATIONS (Python side) -----------------

def route_classifier_tool_impl(question: str) -> Dict[str, Any]:
    q = question.lower()
    department: Optional[str] = None          # <-- key change: no default filter
    intent_type = "guideline"
    notes: List[str] = []

    if any(w in q for w in ["child", "kid", "pediatric", "paediatric"]):
        department = "Pediatrics"
        notes.append("Detected pediatric context.")

    if "asthma" in q:
        department = "Pediatrics"
        intent_type = "medication" if "dose" in q or "salbutamol" in q else "guideline"
        notes.append("Asthma-related question.")

    if "stroke" in q:
        department = "Emergency Medicine"
        intent_type = "guideline"
        notes.append("Stroke-related question.")

    # NEW: chest pain -> emergency
    if any(w in q for w in ["chest pain", "tightness in chest", "pain in chest"]):
        department = "Emergency Medicine"
        intent_type = "workflow"
        notes.append("Chest pain triage is typically Emergency Medicine.")

    if "mri" in q or "scan" in q or "imaging" in q:
        department = "Radiology"
        intent_type = "workflow"
        notes.append("Imaging / workflow question.")

    if "wound" in q or "dressing" in q:
        department = "Nursing"
        intent_type = "guideline"
        notes.append("Nursing wound care question.")

    if any(w in q for w in ["step-by-step", "steps", "process", "workflow"]):
        intent_type = "workflow"
        notes.append("User asked for steps / workflow.")

    return {"department": department, "intent_type": intent_type, "notes": notes}



def search_guidelines_tool_impl(
    query: str,
    department: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    filters: Dict[str, str] = {}
    if department:
        filters["department"] = department

    if searcher is None:
        logger.warning("Qdrant searcher unavailable; returning empty guideline results.")
        return {"query": query, "department": department, "results": [], "warning": "vector_db_unavailable"}

    try:
        results = searcher.search_guidelines(
            query=query,
            filters=filters,
            top_k=top_k,
            score_threshold=SETTINGS.search_score_threshold,  
        )

        
        q_lower = query.lower()
        must_terms = []
        for term in ["chest pain", "stroke", "asthma", "mri", "wound", "fever"]:
            if term in q_lower:
                must_terms.append(term)

        # If query contains a strong term (like chest pain) ensure retrieved chunks mention it
        if must_terms and results:
            def matches_any_term(r: Dict[str, Any]) -> bool:
                hay = " ".join([
                    str(r.get("title", "")).lower(),
                    str(r.get("section_title", "")).lower(),
                    str(r.get("text", "")).lower(),
                ])
                return any(t in hay for t in must_terms)

            filtered = [r for r in results if matches_any_term(r)]
            if not filtered:
                logger.info("Relevance gate removed irrelevant retrievals for query=%r terms=%r", query, must_terms)
                results = []

        return {"query": query, "department": department, "results": results}

    except Exception as e:
        logger.exception("Vector DB search failed: %s", e)
        return {"query": query, "department": department, "results": [], "error": "vector_db_search_failed"}


def summarize_chunks_tool_impl(
    guidelines: List[Dict[str, Any]],
    max_chars: int = 1200,
) -> Dict[str, Any]:
    if not guidelines:
        return {"summary": "No guideline content found."}

    pieces: List[str] = []
    total_len = 0

    for g in guidelines:
        header = f"{g.get('title', '')} – {g.get('section_title', '')}"
        text = (g.get("text") or "").strip().replace("\n", " ")
        chunk = f"[{header}] {text}"
        if total_len + len(chunk) > max_chars:
            break
        pieces.append(chunk)
        total_len += len(chunk)

    return {"summary": " ".join(pieces)}


def workflow_step_extractor_tool_impl(text: str) -> Dict[str, Any]:
    raw_sentences = re.split(r"[.]\s+", text)
    steps: List[str] = []
    for s in raw_sentences:
        s = s.strip(" .\n\t")
        if s:
            steps.append(s)
    return {"steps": [f"Step {i+1}: {txt}" for i, txt in enumerate(steps)]}


def medical_dose_calculator_tool_impl(
    question: str,
    weight_kg: Optional[float] = None,
    mg_per_kg: float = 0.15,
    max_dose_mg: float = 5.0,
) -> Dict[str, Any]:
    if weight_kg is None:
        match = re.search(r"(\d+)\s*kg", question.lower())
        if match:
            weight_kg = float(match.group(1))

    if weight_kg is None:
        return {"warning": "No weight found or provided; unable to calculate dose."}

    raw_dose = weight_kg * mg_per_kg
    dose_mg = min(raw_dose, max_dose_mg)

    return {
        "weight_kg": weight_kg,
        "mg_per_kg": mg_per_kg,
        "raw_dose_mg": round(raw_dose, 2),
        "dose_mg_capped": round(dose_mg, 2),
        "note": "Demo-only calculation; real clinical use requires validated protocols.",
    }


def safety_reflection_tool_impl(
    question: str,
    guideline_summary: str,
    draft_answer: str,
) -> Dict[str, Any]:
    system_msg = (
        "You are a strict reviewer of a hospital guideline assistant.\n"
        "- Ensure the assistant's draft answer is fully supported by the guideline summary.\n"
        "- Do NOT introduce medical advice that is not implied by the summary.\n"
        "- If important information is missing or unclear, fix it.\n"
        "- Always include the disclaimer: "
        "'This summary is based on internal guidelines and does not replace clinical judgment.'"
    )

    user_msg = (
        f"User question:\n{question}\n\n"
        f"Guideline summary:\n{guideline_summary}\n\n"
        f"Draft answer:\n{draft_answer}\n\n"
        "Task: Return the best possible final answer that is safe, precise, and fully supported "
        "by the guideline summary."
    )

    try:
        resp = client.chat.completions.create(
            model=SETTINGS.azure_openai_deployment,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.1,
        )
        final_answer = resp.choices[0].message.content or ""
        return {"final_answer": final_answer}
    except Exception as e:
        logger.exception("OpenAI reflection call failed: %s", e)
        # Fallback: return the draft answer + disclaimer (still safe)
        fallback = (
            f"{draft_answer}\n\n"
            "This summary is based on internal guidelines and does not replace clinical judgment."
        ).strip()
        return {"final_answer": fallback, "warning": "reflection_failed_used_fallback"}


def audit_log_tool_impl(
    question: str,
    tools_used: List[str],
    final_answer_preview: str,
) -> Dict[str, Any]:
    logger.info("[AUDIT] Question=%r Tools=%s Preview=%r", question, tools_used, final_answer_preview[:200])
    return {"logged": True}


# ----------------- TOOL SCHEMA (OpenAI tools=...) -----------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "route_classifier_tool",
            "description": (
                "Classify the user question into a hospital department and intent type "
                "(guideline / workflow / medication)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The raw user question.",
                    }
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_guidelines_tool",
            "description": (
                "Search internal hospital guidelines in the vector database. "
                "Use this to retrieve relevant sections for answering the question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Semantic search query for guidelines.",
                    },
                    "department": {
                        "type": "string",
                        "description": (
                            "Optional department name like 'Pediatrics', 'Emergency Medicine', "
                            "'Radiology', 'Nursing', 'General Medicine'."
                        ),
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Maximum number of guideline sections to retrieve.",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_chunks_tool",
            "description": (
                "Summarize a list of guideline chunks into a shorter text for reasoning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "guidelines": {
                        "type": "array",
                        "description": "List of guideline result objects as returned by search_guidelines_tool.",
                        "items": {"type": "object"},
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum character length of the summary.",
                        "default": 1200,
                    },
                },
                "required": ["guidelines"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "workflow_step_extractor_tool",
            "description": (
                "Extracts step-by-step workflow steps from a guideline summary or long text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The guideline summary or relevant text describing the workflow.",
                    }
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "medical_dose_calculator_tool",
            "description": (
                "Demo-only pediatric salbutamol dose calculator for acute asthma. "
                "Uses mg/kg with maximum dose cap."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The original user question (for extracting weight if needed).",
                    },
                    "weight_kg": {
                        "type": "number",
                        "description": (
                            "Child weight in kilograms. If omitted, the tool will try to extract from the question."
                        ),
                    },
                    "mg_per_kg": {
                        "type": "number",
                        "description": "Dose in mg per kg (default 0.15 mg/kg).",
                        "default": 0.15,
                    },
                    "max_dose_mg": {
                        "type": "number",
                        "description": "Maximum dose per nebulization (default 5 mg).",
                        "default": 5.0,
                    },
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "safety_reflection_tool",
            "description": (
                "Safety and reflection tool. Checks whether the draft answer is fully supported "
                "by the guideline summary, and returns a refined final answer."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The original user question.",
                    },
                    "guideline_summary": {
                        "type": "string",
                        "description": "Summary of relevant guideline content.",
                    },
                    "draft_answer": {
                        "type": "string",
                        "description": "Draft answer to be reviewed and improved.",
                    },
                },
                "required": ["question", "guideline_summary", "draft_answer"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_log_tool",
            "description": (
                "Audit logging tool. Records which tools were used and a short preview of the answer. "
                "Demo-only: prints to console."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The original user question.",
                    },
                    "tools_used": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Names of tools used in this conversation.",
                    },
                    "final_answer_preview": {
                        "type": "string",
                        "description": "First few hundred characters of the answer.",
                    },
                },
                "required": ["question", "tools_used", "final_answer_preview"],
            },
        },
    },
]




SYSTEM_PROMPT = (
    "You are an internal hospital guideline assistant for clinicians and nurses.\n"
    "- You have access to several tools:\n"
    "  1) route_classifier_tool: decide department and intent.\n"
    "  2) search_guidelines_tool: retrieve internal guideline sections.\n"
    "  3) summarize_chunks_tool: summarize guideline sections.\n"
    "  4) workflow_step_extractor_tool: produce clear step-by-step workflows.\n"
    "  5) medical_dose_calculator_tool: demo-only salbutamol dose calculator.\n"
    "  6) safety_reflection_tool: review and refine a draft answer.\n"
    "  7) audit_log_tool: log the interaction (demo-only).\n"
    "- Typical sequence for a clinical question:\n"
    "  a) Call route_classifier_tool.\n"
    "  b) Call search_guidelines_tool with an appropriate query and department.\n"
    "  c) Call summarize_chunks_tool on the retrieved results.\n"
    "  d) For workflow questions, call workflow_step_extractor_tool on the summary.\n"
    "  e) For pediatric asthma dosing questions, call medical_dose_calculator_tool.\n"
    "  f) Form a DRAFT answer using the guideline summary (and steps/dose if used).\n"
    "  g) Call safety_reflection_tool with the question, summary, and DRAFT answer.\n"
    "  h) Use the final_answer from safety_reflection_tool as the final user-facing answer.\n"
    "  i) Optionally call audit_log_tool at the end.\n"
    "- DO NOT answer the user directly until you have called safety_reflection_tool.\n"
    "- Your final answer (with no further tool calls) must be the refined answer after reflection.\n"
    "- Always include this disclaimer at the end:\n"
    "  'This summary is based on internal guidelines and does not replace clinical judgment.'"
)


def run_agent(question: str) -> str:
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    tools_used: List[str] = []
    last_guidelines: List[Dict[str, Any]] = []
    last_summary: str = ""
    final_answer: str = ""

    
    search_calls = 0
    empty_search_streak = 0
    MAX_SEARCH_CALLS = 2  
    force_stop = False
    forced_final = ""

    while True:
        try:
            response = client.chat.completions.create(
                model=SETTINGS.azure_openai_deployment,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=SETTINGS.openai_temperature,
            )
        except Exception as e:
            logger.exception("OpenAI agent step failed: %s", e)
            return (
                "Sorry, I’m unable to process this right now due to an internal error.\n\n"
                "This summary is based on internal guidelines and does not replace clinical judgment."
            )

        msg = response.choices[0].message
        tool_calls = msg.tool_calls

        if tool_calls:
            messages.append(
                {"role": "assistant", "content": msg.content, "tool_calls": tool_calls}
            )

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}

                tools_used.append(tool_name)
                logger.info("Tool called: %s args=%s", tool_name, args)

                try:
                    if tool_name == "route_classifier_tool":
                        result = route_classifier_tool_impl(**args)
                    elif tool_name == "search_guidelines_tool":
                        # --- NEW: stop the repeated search loop ---
                        search_calls += 1
                        if search_calls > MAX_SEARCH_CALLS:
                            logger.info("Max search attempts reached (%s). Forcing empty results.", MAX_SEARCH_CALLS)
                            result = {
                                "query": args.get("query", ""),
                                "department": args.get("department"),
                                "results": [],
                                "warning": "max_search_attempts_reached",
                            }
                        else:
                            result = search_guidelines_tool_impl(**args)

                        last_guidelines = result.get("results", [])

                        
                        if not last_guidelines:
                            empty_search_streak += 1
                        else:
                            empty_search_streak = 0

                        
                        if empty_search_streak >= 2:
                            logger.info("Two consecutive empty searches. Will stop after tool responses.")
                            force_stop = True
                            forced_final = (
                                "There are no specific internal guideline sections currently available for this topic. "
                                "Please refer to your department’s standard protocols or upload the relevant guideline document.\n\n"
                                "This summary is based on internal guidelines and does not replace clinical judgment."
                            )
                    elif tool_name == "summarize_chunks_tool":
                        if "guidelines" not in args or not args["guidelines"]:
                            args["guidelines"] = last_guidelines
                        result = summarize_chunks_tool_impl(**args)
                        last_summary = result.get("summary", "")

                    elif tool_name == "workflow_step_extractor_tool":
                        result = workflow_step_extractor_tool_impl(**args)

                    elif tool_name == "medical_dose_calculator_tool":
                        result = medical_dose_calculator_tool_impl(**args)

                    elif tool_name == "safety_reflection_tool":
                        result = safety_reflection_tool_impl(**args)
                        final_answer = result.get("final_answer", "")

                    elif tool_name == "audit_log_tool":
                        result = audit_log_tool_impl(**args)
                    else:
                        result = {"error": f"Unknown tool: {tool_name}"}

                except Exception as e:
                    logger.exception("Tool execution failed (%s): %s", tool_name, e)
                    result = {"error": f"tool_failed:{tool_name}"}

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(result),
                    }
                )

            continue
        if force_stop:
            return forced_final


        return msg.content or final_answer or ""



def main():
    print("Healthcare Agentic Assistant (Azure OpenAI tools + Qdrant)")
    while True:
        question = input("Question> ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        if not question:
            continue
        answer = run_agent(question)
        print("\n=== FINAL ANSWER ===")
        print(answer)
        print("====================\n")


if __name__ == "__main__":
    main()
