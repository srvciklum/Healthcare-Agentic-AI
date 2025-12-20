# Healthcare Agentic AI – Proof of Concept

This repository contains a **healthcare guideline assistant** that uses:

- **RAG (Retrieval-Augmented Generation)** over internal clinical documents
- **Agentic tool-calling** with multiple tools
- **Safety reflection** before final answers
- A **Qdrant** vector database + **Azure OpenAI** for reasoning

The POC is built to satisfy these 5 capstone goals:

1. **Data Preparation & Contextualization** – prepare relevant guideline data your agent uses  
2. **RAG Pipeline Design** – embeddings + vector store (Qdrant)  
3. **Reasoning & Reflection** – the agent can analyze and self-correct  
4. **Tool-Calling Mechanisms** – agent calls tools based on reasoning  
5. **Evaluation** – use a small question set to judge accuracy, relevance, clarity

---

## 1. Tech Stack

**Language & Runtime**

- Python 3.11+

**Core Libraries**

- `openai` – unified SDK for Azure OpenAI chat & tools
- `qdrant-client` – Python client for Qdrant vector DB
- `sentence-transformers` – used offline to embed guideline chunks
- `python-dotenv` (optional) – for local environment variable management

**Infrastructure**

- **Azure OpenAI** (Chat completions – agent + reflection)  
- **Qdrant** (Docker, local vector DB)  
- Local JSON file for chunk metadata: `chunks_metadata.json`

---

## 2. Repository Structure

```text
.
├─ chunks/chunks_metadata.json   # Chunked guideline metadata (doc_id, section, text, etc.)
├─ Documents                     # JSON file containing SOP
├─ search_guidelines_qdrant.py   # QdrantGuidelineSearcher (RAG search)
├─ chunk_documents.py            # documents chunked for loading into vector DB. Chunked documents will be loaded into metadata folder
├─ ingest_quadrant.py            # Python file for ingesting documents and loading into Vector DB
├─ agentic_healthcare_agent.py   # Main agent loop + 7 tools + reflection
├─ architecture.mmd              # Mermaid diagram for architecture
├─ README.md                     # This file
└─ requirements.txt              # (Optional) Python dependencies
```
---

## 3. Procedure To Run

 **Install dependencies :**
 ```text
pip install rich black
pip install sentence-transformers numpy
pip install qdrant-client==1.15.1
python -m pip install --upgrade pip
pip install openai
pip install python-dotenv
pip install pytest pytest-mock
pip install coverage
```
**Qudrant Set up :**
 - Quadrant must be set up in docker and it must be running at "http://localhost:6333"
 - Name of the Collection - "healthcare_guidelines_new"
   
 ```text
 python -m venv venv
 source venv/bin/activate
 docker run -p 6333:6333 qdrant/qdrant
 python .\agentic_healthcare_guide.py
```
- You’ll see a CLI prompt like:
```text
 Healthcare Agentic Assistant (Azure OpenAI tools + Qdrant)
 Type your question, or 'exit' to quit.
```
**Following are the sample Questions to ask :**
  - What is the step-by-step process for ordering an MRI according to hospital workflow?
  - What are the admission criteria for a child with an acute asthma exacerbation?
  - Summarize the initial assessment steps for a child arriving with an asthma attack
  - What should be done in the first 10 minutes when evaluating a patient with suspected stroke?
  - What are the steps for performing a dressing change for a surgical wound?
  



## 4. Documentation




**1. Objective**
This POC demonstrates an Agentic AI system that uses hospital clinical guidelines to answer clinician questions using:
- Retrieval-Augmented Generation (RAG)
- A reflection mechanism
- A agentic workflow
- Five internal clinical documents were embedded and stored in Qdrant.

**2.1 Data Preparation & Contextualization**
- Five healthcare guidelines authored.
- Chunked with metadata.
- Embedded and stored in Qdrant.

**2.2 RAG Pipeline**
- QdrantGuidelineSearcher performs vector search.
- Top-K guideline sections retrieved with filters.

**2.3 Agentic Reasoning & Reflection**
- Tool-calling loops with Azure OpenAI.
- Dynamic choice of tools.
- Mandatory safety_reflection_tool before final answer.

**2.4 Tools Implemented**
1) route_classifier_tool – detects department + intent.
2) search_guidelines_tool – retrieves chunks via RAG.
3) summarize_chunks_tool – compresses guideline text.
4) workflow_step_extractor_tool – converts text into steps.
5) medical_dose_calculator_tool – demo-only mg/kg calculator.
6) safety_reflection_tool – validates and refines answers.
7) audit_log_tool – logs tools used.

**2.5 Evaluation**
Evaluated on accuracy, relevance, clarity, and safety.

**3. Agent Workflow Overview**
1. User question
2. route_classifier_tool
3. search_guidelines_tool
4. summarize_chunks_tool
5. workflow_step_extractor_tool or medical_dose_calculator_tool
6. safety_reflection_tool
7. audit_log_tool
8. Final answer

**4. Demo Questions and Tool Paths**

Q1. MRI Workflow
Tools: route → search → summarize → workflow_extract → reflection → audit

Q2. Pediatric Asthma Admission
Tools: route → search → summarize → reflection → audit

Q3. Asthma Initial Assessment Summary
Tools: route → search → summarize → reflection → audit

Q4. Stroke First 10 Minutes
Tools: route → search → summarize → (optional workflow_extract) → reflection → audit

Q5. Wound Dressing Change Steps
Tools: route → search → summarize → workflow_extract → reflection → audit

**5. Final Notes**
- Answers strictly grounded in guidelines.
- Reflection enforces safety.
- Demonstrates real agentic behavior.
=======
# Healthcare-Agentic-AI
HealthCare Agentic Project for Capstone Project

