import os
import json
import re
from typing import Any, Dict, List, Optional

from openai import OpenAI
from search_guidelines_qdrant import QdrantGuidelineSearcher


# ----------------- OPENAI / AZURE CONFIG -----------------

AZURE_OPENAI_ENDPOINT="https://openaipocsrikanthciklum.openai.azure.com/"
AZURE_OPENAI_API_KEY="<Removed>"
AZURE_OPENAI_API_VERSION="2024-12-01-preview"
AZURE_OPENAI_DEPLOYMENT="gpt-4.1"

if not (AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY and AZURE_OPENAI_DEPLOYMENT):
    raise RuntimeError(
        "Missing one of AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY / AZURE_OPENAI_CHAT_DEPLOYMENT"
    )

client = OpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    base_url=f"{AZURE_OPENAI_ENDPOINT}/openai/deployments/{AZURE_OPENAI_DEPLOYMENT}",
    default_query={"api-version": AZURE_OPENAI_API_VERSION},
)

searcher = QdrantGuidelineSearcher()


# ----------------- TOOL IMPLEMENTATIONS (Python side) -----------------

def route_classifier_tool_impl(question: str) -> Dict[str, Any]:
    """
    Decide department + intent_type based on the question.

    intent_type examples:
      - 'guideline'
      - 'workflow'
      - 'medication'
    """
    q = question.lower()
    department = "General Medicine"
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

    return {
        "department": department,
        "intent_type": intent_type,
        "notes": notes,
    }


def search_guidelines_tool_impl(
    query: str,
    department: Optional[str] = None,
    top_k: int = 3,
) -> Dict[str, Any]:
    """
    Call QdrantGuidelineSearcher and return guideline sections.
    """
    filters: Dict[str, str] = {}
    if department:
        filters["department"] = department

    results = searcher.search_guidelines(
        query=query,
        filters=filters,
        top_k=top_k,
        score_threshold=0.3,
    )

    return {
        "query": query,
        "department": department,
        "results": results,
    }


def summarize_chunks_tool_impl(
    guidelines: List[Dict[str, Any]],
    max_chars: int = 1200,
) -> Dict[str, Any]:
    """
    Simple concatenation-based summarizer.
    """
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

    summary = " ".join(pieces)
    return {"summary": summary}


def workflow_step_extractor_tool_impl(text: str) -> Dict[str, Any]:
    """
    Very simple heuristic workflow step extractor.
    """
    raw_sentences = re.split(r"[.]\s+", text)
    steps: List[str] = []
    for s in raw_sentences:
        s = s.strip(" .\n\t")
        if not s:
            continue
        steps.append(s)

    formatted = [f"Step {i+1}: {txt}" for i, txt in enumerate(steps)]
    return {"steps": formatted}


def medical_dose_calculator_tool_impl(
    question: str,
    weight_kg: Optional[float] = None,
    mg_per_kg: float = 0.15,
    max_dose_mg: float = 5.0,
) -> Dict[str, Any]:
    """
    Demo-only pediatric salbutamol nebulization calculator.

    - If weight_kg not provided, try to extract from question (e.g. '25 kg').
    - Dose = weight_kg * mg_per_kg, capped at max_dose_mg.
    """
    if weight_kg is None:
        match = re.search(r"(\d+)\s*kg", question.lower())
        if match:
            weight_kg = float(match.group(1))

    if weight_kg is None:
        return {
            "warning": "No weight found or provided; unable to calculate dose.",
        }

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
    """
    LLM-based reflection tool:
    - Ensures draft answer is supported by guideline_summary.
    - Fixes missing or unsafe content.
    """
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

    resp = client.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.1,
    )

    final_answer = resp.choices[0].message.content or ""

    return {
        "final_answer": final_answer,
    }


def audit_log_tool_impl(
    question: str,
    tools_used: List[str],
    final_answer_preview: str,
) -> Dict[str, Any]:
    """
    Demo-only audit logger: prints to console.
    """
    print("\n[AUDIT LOG] ---")
    print(f"Question   : {question}")
    print(f"Tools used : {tools_used}")
    print(f"Answer preview (first 200 chars): {final_answer_preview[:200]!r}")
    print("[AUDIT LOG] ---\n")

    return {
        "logged": True,
    }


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


# ----------------- AGENT LOOP (no LangGraph) -----------------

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
    last_draft_answer: str = ""
    final_answer: str = ""

    while True:
        response = client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
            temperature=0.2,
        )

        msg = response.choices[0].message

        # Log assistant content (if any)
        if msg.content:
            print("\n[ASSISTANT] (thinking) ->")
            print(msg.content[:300], "...\n")

        tool_calls = msg.tool_calls

        if tool_calls:
            # Assistant requested tools
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content,
                    "tool_calls": tool_calls,
                }
            )

            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                raw_args = tool_call.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                except json.JSONDecodeError:
                    args = {}

                tools_used.append(tool_name)

                print(f"[AGENT] Tool called: {tool_name} with args={args}")

                # Dispatch to the correct implementation
                if tool_name == "route_classifier_tool":
                    result = route_classifier_tool_impl(**args)

                elif tool_name == "search_guidelines_tool":
                    result = search_guidelines_tool_impl(**args)
                    last_guidelines = result.get("results", [])

                elif tool_name == "summarize_chunks_tool":
                    # guidelines is expected as a list of objects
                    if "guidelines" not in args or not args["guidelines"]:
                        args["guidelines"] = last_guidelines
                    result = summarize_chunks_tool_impl(**args)
                    last_summary = result.get("summary", "")

                elif tool_name == "workflow_step_extractor_tool":
                    result = workflow_step_extractor_tool_impl(**args)

                elif tool_name == "medical_dose_calculator_tool":
                    result = medical_dose_calculator_tool_impl(**args)

                elif tool_name == "safety_reflection_tool":
                    # we also track final answer from reflection
                    result = safety_reflection_tool_impl(**args)
                    final_answer = result.get("final_answer", "")

                elif tool_name == "audit_log_tool":
                    result = audit_log_tool_impl(**args)

                else:
                    result = {"error": f"Unknown tool: {tool_name}"}

                print(f"[AGENT] Tool result (preview): {str(result)[:2000]}...\n")

                # Add tool result message back to messages
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": tool_name,
                        "content": json.dumps(result),
                    }
                )

            # Loop to let the model see the tool results and decide next step
            continue

        else:
            # No tool calls: this should be the final user-facing answer
            final_answer = msg.content or ""
            break

    # Optionally ensure we have a final answer
    return final_answer


def main():
    print("Healthcare Agentic Assistant (Azure OpenAI tools + Qdrant)")
    print("Type your question, or 'exit' to quit.\n")

    print("Example questions you can try:")
    print("  1) What are the admission criteria for pediatric asthma?")
    print("  2) What is the step-by-step process to order an MRI for an inpatient?")
    print("  3) What are the red flag conditions in adult fever that require immediate escalation?")
    print("  4) For a 25 kg child with acute asthma, what salbutamol nebulization dose should be given according to our protocol?\n")

    while True:
        question = input("Question> ").strip()
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break

        answer = run_agent(question)
        print("\n=== FINAL ANSWER ===")
        print(answer)
        print("====================\n")


if __name__ == "__main__":
    main()
