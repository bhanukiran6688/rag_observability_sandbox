# 🔎 RAG Observability Sandbox

## 1. 📘 Project Description

RAG Observability Sandbox is a lightweight, local-first project designed to explore how Retrieval-Augmented Generation (RAG) systems behave under normal and failure conditions. It combines document ingestion, embedding-based retrieval, prompt construction, response generation, observability, evaluation, and debugging into a single structured codebase.

The project is intentionally built as a practical lab rather than a production platform. Its purpose is to help developers understand how a RAG pipeline works end to end, how failures appear in different stages, and how traces, metrics, and debugging tools can be used to analyze system behavior.

---

## 2. 🎯 Goal and Scope

### Goal
The primary goal of this project is to build a small but complete RAG system that is easy to inspect, test, and debug.

### Scope
This project focuses on:

- building a local RAG pipeline over structured JSON documents
- indexing chunks using embeddings and FAISS
- answering user queries using retrieved context
- injecting controlled failures into retrieval, context, prompt, and generation stages
- tracking traces, logs, token usage, latency, and estimated cost
- evaluating retrieval and answer quality
- supporting trace inspection and root-cause debugging

This project does **not** aim to be a production-grade multi-tenant platform, distributed system, or enterprise deployment framework.

---

## 3. 🔄 Execution Flow

Below is the end-to-end flow from request input to final response:

1. **User Request Input**
   - A query is submitted through the API or CLI.

2. **Request Parsing**
   - The query request is validated.
   - Runtime options such as `top_k`, reranking, and failure toggles are loaded.

3. **Retrieval Preparation**
   - Retrieval-related failure rules are applied if enabled.
   - Metadata filters and effective retrieval settings are finalized.

4. **Vector Retrieval**
   - The query is embedded.
   - FAISS is used to retrieve the most relevant chunk candidates.

5. **Optional Reranking**
   - Retrieved chunks may be reranked using a simple reranking layer.

6. **Context Selection**
   - Final context chunks are selected.
   - Context-related failure toggles such as truncation, shuffle, or reduced context size may be applied.

7. **Prompt Construction**
   - The final grounded prompt is created using the selected context and the user query.
   - Prompt weakening or grounding-removal toggles may be applied if configured.

8. **Response Generation**
   - The prompt is sent to the configured LLM provider.
   - A grounded answer is generated.

9. **Post-Processing**
   - The generated answer is normalized and cleaned.

10. **Observability Capture**
    - Request traces, stage latencies, token estimates, and cost estimates are recorded.
    - OpenTelemetry spans and structured logs are emitted.
    - A readable local trace summary is stored.

11. **Response Return**
    - The final response is returned to the caller along with debugging metadata where applicable.

12. **Evaluation and Debugging**
    - The pipeline can be benchmarked against a question bank.
    - Stored traces can be inspected, compared, and analyzed for likely root causes.

---

## 4. 🤖 List of Agentic AI / RAG Features Available

### RAG Features
- Document ingestion from local JSON datasets
- Schema validation for chunk records
- Chunk-to-document transformation
- Embedding-based semantic retrieval
- FAISS vector indexing and search
- Metadata-aware filtering
- Optional reranking
- Context assembly and rendering
- Grounded prompt generation
- Answer post-processing

### Agentic / Debugging / Analysis Features
- Config-driven failure injection
- Retrieval failure simulation
- Context failure simulation
- Prompt degradation simulation
- Generation degradation controls
- Request-level tracing
- Structured logging
- Token usage estimation
- Cost estimation
- Stage-level latency tracking
- Evaluation runner for benchmark questions
- Retrieval metrics computation
- Answer quality scoring
- Trace inspection by request ID
- Trace comparison between runs
- Root-cause analysis helper
- Human-readable failure explanation

---

## 5. 🧰 Tech Stack

- **Language:** Python
- **API Layer:** FastAPI
- **CLI:** Typer
- **Validation & Settings:** Pydantic, pydantic-settings
- **Vector Search:** FAISS
- **Embeddings / LLM Access:** OpenAI SDK, Azure OpenAI, Gemini support
- **Observability:** OpenTelemetry, structured logging, local JSONL trace storage
- **Utilities:** Rich, tiktoken, numpy

---

## 6. ⚙️ Setup Instructions

### Prerequisites
- Python 3.11+ recommended
- Virtual environment recommended
- Valid API credentials for the chosen model provider
- Local dataset folders and evaluation files prepared

### Setup Steps
1. Clone the repository.
2. Create and activate a virtual environment.
3. Install the dependencies from `requirements.txt`.
4. Create a `.env` file using `.env.example` as the reference.
5. Set the required provider credentials:
   - Azure OpenAI, or
   - OpenAI, or
   - Gemini
6. Ensure dataset files are available under the configured data directory.
7. Ensure evaluation files are available under the configured eval directory.

---

## 7. ▶️ How to Run & Test

### Run data ingestion
Use the ingestion script to validate dataset chunks, create embeddings, and build the FAISS index.

### Run a single query
Use the query script or API endpoint to submit a question and inspect:
- answer
- retrieved chunks
- selected context
- prompt
- trace summary

### Run benchmark evaluation
Use the evaluation script to run the question bank and generate:
- retrieval metrics
- answer metrics
- aggregate evaluation summary
- saved benchmark results

### Inspect traces
Use the trace inspection script to:
- inspect a single request trace
- see retrieved vs selected chunks
- generate a simple failure explanation

### Compare traces
Use the comparison script to:
- compare two request traces side by side
- analyze changes in retrieval, context, prompt, latency, and answer quality

### Test coverage areas
Recommended testing should cover:
- ingestion correctness
- retrieval quality
- prompt construction
- failure toggles
- observability output
- evaluation output
- debug tool behavior

---

## 8. ⚠️ Limitations

- Corpus switching is modeled in the design, but dynamic per-request corpus index switching may require additional wiring depending on runtime setup.
- The reranking approach is intentionally simple and heuristic-based.
- Token and cost values are approximate unless fully integrated with provider-native usage metadata.
- Some evaluation metrics are heuristic rather than LLM-judge based.
- The project is optimized for learning, debugging, and experimentation rather than production scale.
- Observability is intentionally lightweight and local-friendly rather than enterprise-grade by default.
- Some advanced agentic behaviors such as long-horizon planning, tool orchestration chains, or autonomous recovery loops are out of scope.

---

## 9. 📄 License

MIT