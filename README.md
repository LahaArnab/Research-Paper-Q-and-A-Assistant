# Research Paper Q&A Assistant

This project is a capstone implementation of a Research Paper Question Answering system built with retrieval-augmented generation (RAG).
It allows users to upload research paper PDFs, parse and index their contents, and ask grounded questions about methodology, results, datasets, limitations, and future work.

The system combines:

- LangGraph orchestration
- ChromaDB vector retrieval
- PDF parsing with validation
- Conversation memory
- Faithfulness scoring and retry logic
- Streamlit deployment for interactive use

## 1. Project Structure

- `day13_capstone.ipynb`: Full capstone notebook (implementation, tests, evaluation)
- `agent.py`: Shared agent module (state schema, nodes, graph assembly)
- `capstone_streamlit.py`: Streamlit chat application with PDF upload
- `requirements.txt`: Python dependencies
- `README.md`: Project documentation

## 2. Problem Statement

Researchers often spend significant time manually reading long papers to find specific details.
This assistant reduces that effort by retrieving and synthesizing answers from indexed paper content while enforcing strict grounding.

Primary goal:

- Provide faithful, context-grounded answers from paper content
- Avoid hallucinated methods, results, or claims

## 3. Key Features

- Research-domain RAG with 10+ knowledge documents
- Dynamic PDF extraction tool node for uploaded papers
- Intelligent routing across retrieval, memory-only, and PDF extraction flows
- Faithfulness evaluation loop with bounded retries
- Optional citation appending based on retrieved sources
- Deployment-ready Streamlit UI

## 4. Structural Pipeline

The assistant follows a 9-node graph pipeline.

```mermaid
flowchart TD
	A[User Question] --> B[memory_node]
	B --> C[router_node]

	C -->|retrieve| D[retrieval_node]
	C -->|memory_only| E[skip_node]
	C -->|pdf_extract| F[pdf_extract_node]

	D --> G[answer_node]
	E --> G
	F --> G

	G --> H[eval_node]
	H -->|score below threshold and retries left| G
	H -->|acceptable or max retries| I[citation_node]
	I --> J[save_node]
	J --> K[END]
```

### Pipeline Stage Summary

1. memory_node: adds user question to short conversation window
2. router_node: selects route (`retrieve`, `memory_only`, `pdf_extract`)
3. retrieval_node / skip_node / pdf_extract_node: gathers context
4. answer_node: generates grounded response using context + conversation
5. eval_node: scores faithfulness and triggers retry if needed
6. citation_node: appends source metadata when citation is requested
7. save_node: stores assistant response in conversation memory

## 5. State Design

Core state fields include:

- `question`: current user question
- `messages`: short memory window
- `paper_name`: active paper identifier
- `route`: selected route (`retrieve`, `memory_only`, `pdf_extract`)
- `retrieved`: assembled context
- `sources`: context source labels
- `pdf_path`: uploaded file path
- `extracted_text`: parsed raw PDF text
- `answer`: final response
- `faithfulness`: score from eval node
- `eval_retries`: retry counter
- `citation_needed`: citation control flag

## 6. Setup Instructions

### Prerequisites

- Python 3.10+ recommended
- Access to a Groq API key

### Environment Setup

1. Open terminal in project directory
2. Create and activate virtual environment (recommended)
3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Create `.env` file with:

```env
GROQ_API_KEY=your_groq_api_key_here
```

## 7. Run Notebook Workflow

Open `day13_capstone.ipynb` and run cells top-to-bottom.

Recommended order:

1. Setup cells (`%pip` + imports)
2. Knowledge base construction and retrieval smoke test
3. State + node definitions
4. Graph assembly
5. Test suite execution (10 tests + red-team checks)
6. Evaluation section (RAGAS/manual fallback)
7. Deployment generation cell

If the notebook reports missing modules:

- Run the corresponding `%pip install ...` cell
- Restart kernel
- Re-run from setup section

## 8. Run Streamlit Application

```bash
streamlit run capstone_streamlit.py
```

Usage flow:

1. Upload a research paper PDF in sidebar
2. Parse and index the PDF
3. Ask targeted research questions in chat
4. Review route, faithfulness score, and source labels

## 9. Run Shared Agent Module

```bash
python agent.py
```

This runs a demo query and validates baseline agent execution.

## 10. Evaluation Notes

- RAGAS may require additional provider setup depending on runtime config
- The notebook includes a manual faithfulness fallback scorer using your configured LLM
- Manual scorer enables evaluation continuity even when RAGAS backend is unavailable

## 11. Error Handling and Safety

PDF parsing logic includes:

- File existence check
- Extension validation (`.pdf` only)
- Size limit guard (50 MB)
- Corruption-safe exception handling
- Non-crashing error messages returned to graph state

Answering safeguards include:

- Explicit grounding prompt rules
- "Not discussed in paper" fallback response
- Faithfulness gate with bounded retries

## 12. Deliverables

- Completed notebook: `day13_capstone.ipynb`
- Deployment app: `capstone_streamlit.py`
- Shared module: `agent.py`

## 13. Suggested Next Improvements

- Add page-level citation extraction
- Add section-aware chunking with metadata labels
- Add multi-paper comparison mode
- Add persistent vector store for cross-session reuse
