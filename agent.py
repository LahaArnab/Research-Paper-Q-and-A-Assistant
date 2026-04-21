"""Research Paper Q&A assistant core agent.

Implements a 9-node LangGraph workflow with:
- ChromaDB retrieval over a paper knowledge base
- PDF extraction tool node with validation
- Faithfulness evaluation loop
- Optional citation formatting node
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict

import chromadb
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


MAX_PDF_SIZE_MB = 50
FAITHFULNESS_THRESHOLD = 0.7
MAX_EVAL_RETRIES = 2


class ResearchPaperState(TypedDict, total=False):
    # Input
    question: str

    # Memory & Session
    messages: List[Dict[str, str]]
    paper_name: str

    # Routing
    route: str  # retrieve | memory_only | pdf_extract

    # RAG
    retrieved: str
    sources: List[str]

    # PDF tool
    pdf_path: str
    extracted_text: str

    # Answer
    answer: str

    # Quality control
    faithfulness: float
    eval_retries: int
    citation_needed: bool


DEFAULT_DOCUMENTS: List[Dict[str, str]] = [
    {
        "id": "doc_001",
        "topic": "Methodology: Transformer architecture",
        "text": (
            "The paper proposes an encoder-decoder architecture using self-attention as the "
            "core mechanism for sequence modeling. Instead of recurrence, each token attends "
            "to every other token through multi-head attention, allowing parallel computation. "
            "Residual connections and layer normalization stabilize training. Position information "
            "is injected through sinusoidal positional encodings. The model uses stacked blocks in "
            "both encoder and decoder, where feed-forward layers follow attention operations."
        ),
    },
    {
        "id": "doc_002",
        "topic": "Results: Machine translation benchmarks",
        "text": (
            "The experiments show strong performance on benchmark translation tasks with improved "
            "BLEU scores compared with recurrent baselines. Training is significantly faster due to "
            "parallelization across sequence positions. The largest gains are observed when scaling "
            "model size and using multiple attention heads. The results demonstrate that attention-only "
            "models can achieve state-of-the-art quality while reducing training cost and complexity."
        ),
    },
    {
        "id": "doc_003",
        "topic": "Limitations and future work",
        "text": (
            "A key limitation is quadratic complexity with sequence length in full self-attention, "
            "which can become expensive for long documents. The paper highlights the need for efficient "
            "attention approximations and improved handling of very long context windows. Future work also "
            "includes adaptation to additional modalities and stronger regularization for small datasets."
        ),
    },
    {
        "id": "doc_004",
        "topic": "Literature review context",
        "text": (
            "Prior sequence models relied heavily on RNNs or CNNs with attention layers attached as a "
            "supporting component. The reviewed work positions attention as a complementary operation, "
            "whereas this research makes attention the central computational primitive. Related studies "
            "show benefits from gating and recurrence, but they often require sequential processing and "
            "longer training times for large corpora."
        ),
    },
    {
        "id": "doc_005",
        "topic": "Dataset description",
        "text": (
            "Experiments are conducted on large parallel text corpora with standardized train, validation, "
            "and test splits. Data preprocessing includes tokenization, filtering overly long sequences, and "
            "subword segmentation. The paper reports dataset statistics such as sentence counts and average "
            "lengths, enabling reproducibility and fair comparison against prior methods using identical splits."
        ),
    },
    {
        "id": "doc_006",
        "topic": "Evaluation framework",
        "text": (
            "The evaluation protocol uses task-specific metrics and compares against strong baseline systems. "
            "Multiple runs are used to account for optimization variance. Model selection is based on validation "
            "performance while final reporting uses held-out test sets. Ablation studies isolate the contribution "
            "of architectural components, including attention heads, hidden dimensions, and depth."
        ),
    },
    {
        "id": "doc_007",
        "topic": "Comparison with baselines",
        "text": (
            "Compared with recurrent and convolutional baselines, the proposed method improves both quality and "
            "training speed. Baseline models require sequential operations that limit throughput, while the proposed "
            "approach benefits from GPU parallelism. The analysis shows that the gap widens as dataset size and model "
            "capacity increase, indicating better scaling behavior under realistic training conditions."
        ),
    },
    {
        "id": "doc_008",
        "topic": "Implementation details",
        "text": (
            "The implementation uses dropout for regularization, Adam-based optimization, and a learning rate "
            "schedule with warm-up steps followed by decay. Label smoothing is applied to improve calibration. "
            "Batching strategies maximize hardware utilization while maintaining stable gradient estimates. "
            "Checkpointing and deterministic seeds support reproducibility across runs and hyperparameter sweeps."
        ),
    },
    {
        "id": "doc_009",
        "topic": "Key findings and contributions",
        "text": (
            "The central contribution is demonstrating that attention mechanisms alone can replace recurrence for "
            "high-quality sequence transduction. The model delivers strong benchmark performance and improved efficiency. "
            "The work provides a clear, modular architecture that became a foundation for later large language models, "
            "influencing both academia and production NLP systems."
        ),
    },
    {
        "id": "doc_010",
        "topic": "Hyperparameter configuration",
        "text": (
            "Hyperparameters include embedding dimension, number of layers, attention heads, dropout probability, "
            "optimizer coefficients, and warm-up schedule length. The paper reports selected values and notes that "
            "larger models improve quality at increased compute cost. Effective tuning requires balancing training "
            "budget with generalization and using validation-based early stopping or checkpoint selection."
        ),
    },
]


def _load_llm() -> ChatGroq:
    load_dotenv()
    return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)


def _extract_pdf_text(pdf_path: str) -> str:
    path = Path(pdf_path)
    if not path.exists():
        return "ERROR: PDF file does not exist."
    if path.suffix.lower() != ".pdf":
        return "ERROR: Invalid file type. Please upload a .pdf file."

    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_PDF_SIZE_MB:
        return f"ERROR: PDF too large ({size_mb:.1f} MB). Maximum allowed size is {MAX_PDF_SIZE_MB} MB."

    try:
        reader = PdfReader(str(path))
        pages = []
        for page in reader.pages:
            pages.append((page.extract_text() or "").strip())
        text = "\n\n".join(p for p in pages if p)
        if not text.strip():
            return "ERROR: PDF parsed but no extractable text was found."
        return text
    except Exception as exc:
        return f"ERROR: Failed to parse PDF. Reason: {exc}"


class ResearchPaperQAAgent:
    def __init__(self, documents: Optional[List[Dict[str, str]]] = None) -> None:
        self.documents = documents or DEFAULT_DOCUMENTS
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.Client()

        try:
            self.client.delete_collection("paper_kb")
        except Exception:
            pass

        self.collection = self.client.create_collection("paper_kb")
        self._index_documents(self.documents)

        self.llm = _load_llm()
        self.app = self._build_graph()

    def _index_documents(self, documents: List[Dict[str, str]]) -> None:
        texts = [d["text"] for d in documents]
        ids = [d["id"] for d in documents]
        embeddings = self.embedder.encode(texts).tolist()
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{"topic": d["topic"], "source": "kb"} for d in documents],
        )

    def upsert_extracted_pdf(self, paper_name: str, extracted_text: str) -> None:
        chunks = [c.strip() for c in extracted_text.split("\n\n") if len(c.strip()) > 80]
        if not chunks:
            return

        chunk_docs = []
        for i, chunk in enumerate(chunks[:30]):
            chunk_docs.append(
                {
                    "id": f"{paper_name}_chunk_{i:03d}",
                    "topic": f"{paper_name} section {i+1}",
                    "text": chunk,
                }
            )

        texts = [d["text"] for d in chunk_docs]
        ids = [d["id"] for d in chunk_docs]
        embeddings = self.embedder.encode(texts).tolist()
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=[{"topic": d["topic"], "source": paper_name} for d in chunk_docs],
        )

    def _build_graph(self):
        # Node 1: memory
        def memory_node(state: ResearchPaperState) -> Dict[str, Any]:
            msgs = state.get("messages", [])
            msgs = msgs + [{"role": "user", "content": state["question"]}]
            if len(msgs) > 6:
                msgs = msgs[-6:]
            return {"messages": msgs}

        # Node 2: router
        def router_node(state: ResearchPaperState) -> Dict[str, Any]:
            question = state["question"]
            recent = "; ".join(
                f"{m['role']}: {m['content'][:80]}" for m in state.get("messages", [])[-3:-1]
            ) or "none"

            prompt = f"""You are a routing controller for a Research Paper Q&A assistant.
Choose one route for the current user request:
- retrieve: answer from indexed paper sections in the knowledge base
- memory_only: follow-up that can be answered from recent conversation only
- pdf_extract: user wants to upload/parse a new PDF or asks to analyze an attached paper

Recent conversation: {recent}
Current question: {question}

Return only one word: retrieve / memory_only / pdf_extract"""

            decision = self.llm.invoke(prompt).content.strip().lower()
            if "memory" in decision:
                route = "memory_only"
            elif "pdf" in decision or "extract" in decision or "upload" in decision:
                route = "pdf_extract"
            else:
                route = "retrieve"

            citation_needed = any(k in question.lower() for k in ["cite", "citation", "source", "page"])
            return {"route": route, "citation_needed": citation_needed}

        # Node 3: retrieval
        def retrieval_node(state: ResearchPaperState) -> Dict[str, Any]:
            q_emb = self.embedder.encode([state["question"]]).tolist()
            results = self.collection.query(query_embeddings=q_emb, n_results=3)
            chunks = results["documents"][0]
            topics = [m["topic"] for m in results["metadatas"][0]]
            context = "\n\n---\n\n".join(f"[{topics[i]}]\n{chunks[i]}" for i in range(len(chunks)))
            return {"retrieved": context, "sources": topics}

        # Node 4: skip
        def skip_node(_: ResearchPaperState) -> Dict[str, Any]:
            return {"retrieved": "", "sources": []}

        # Node 5: pdf extract tool
        def pdf_extract_node(state: ResearchPaperState) -> Dict[str, Any]:
            pdf_path = state.get("pdf_path", "").strip()
            if not pdf_path:
                return {
                    "extracted_text": "ERROR: No PDF path provided in state['pdf_path'].",
                    "retrieved": "",
                    "sources": [],
                }

            extracted = _extract_pdf_text(pdf_path)
            if extracted.startswith("ERROR:"):
                return {"extracted_text": extracted, "retrieved": extracted, "sources": ["pdf_tool_error"]}

            paper_name = state.get("paper_name") or Path(pdf_path).stem
            self.upsert_extracted_pdf(paper_name, extracted)

            preview = extracted[:1800]
            return {
                "paper_name": paper_name,
                "extracted_text": extracted,
                "retrieved": f"[Parsed PDF: {paper_name}]\n{preview}",
                "sources": [f"uploaded:{paper_name}"],
            }

        # Node 6: answer
        def answer_node(state: ResearchPaperState) -> Dict[str, Any]:
            question = state["question"]
            retrieved = state.get("retrieved", "")
            messages = state.get("messages", [])
            retries = state.get("eval_retries", 0)

            if retrieved:
                system_content = (
                    "You are a research paper assistant. Answer ONLY using the provided paper context. "
                    "If the answer is not present in the context, say exactly: This finding is not discussed in the paper. "
                    "Never invent methodology, numbers, or results.\n\n"
                    f"CONTEXT:\n{retrieved}"
                )
            else:
                system_content = (
                    "You are a research paper assistant. Answer only from conversation memory and "
                    "avoid making unsupported claims."
                )

            if retries > 0:
                system_content += "\n\nIMPORTANT: Retry with stricter grounding to context."

            lc_messages = [SystemMessage(content=system_content)]
            for msg in messages[:-1]:
                if msg["role"] == "user":
                    lc_messages.append(HumanMessage(content=msg["content"]))
                else:
                    lc_messages.append(AIMessage(content=msg["content"]))
            lc_messages.append(HumanMessage(content=question))

            response = self.llm.invoke(lc_messages)
            return {"answer": response.content}

        # Node 7: eval
        def eval_node(state: ResearchPaperState) -> Dict[str, Any]:
            answer = state.get("answer", "")
            context = state.get("retrieved", "")[:900]
            retries = state.get("eval_retries", 0)

            if not context:
                return {"faithfulness": 1.0, "eval_retries": retries + 1}

            prompt = f"""Rate faithfulness of the answer against context on 0.0 to 1.0.
Return only a number.

Context: {context}
Answer: {answer[:500]}"""
            raw = self.llm.invoke(prompt).content.strip()
            try:
                score = float(raw.split()[0].replace(",", "."))
                score = max(0.0, min(1.0, score))
            except Exception:
                score = 0.5

            return {"faithfulness": score, "eval_retries": retries + 1}

        # Node 8: citation
        def citation_node(state: ResearchPaperState) -> Dict[str, Any]:
            answer = state.get("answer", "")
            sources = state.get("sources", [])
            citation_needed = state.get("citation_needed", False)
            if not citation_needed or not sources:
                return {"answer": answer}

            source_text = ", ".join(sources)
            cited_answer = f"{answer}\n\n[Cited from: {source_text}]"
            return {"answer": cited_answer}

        # Node 9: save
        def save_node(state: ResearchPaperState) -> Dict[str, Any]:
            msgs = state.get("messages", [])
            msgs = msgs + [{"role": "assistant", "content": state.get("answer", "")}] 
            return {"messages": msgs}

        def route_decision(state: ResearchPaperState) -> str:
            route = state.get("route", "retrieve")
            if route == "memory_only":
                return "skip"
            if route == "pdf_extract":
                return "pdf_extract"
            return "retrieve"

        def eval_decision(state: ResearchPaperState) -> str:
            score = state.get("faithfulness", 1.0)
            retries = state.get("eval_retries", 0)
            if score >= FAITHFULNESS_THRESHOLD or retries >= MAX_EVAL_RETRIES:
                return "citation"
            return "answer"

        graph = StateGraph(ResearchPaperState)
        graph.add_node("memory", memory_node)
        graph.add_node("router", router_node)
        graph.add_node("retrieve", retrieval_node)
        graph.add_node("skip", skip_node)
        graph.add_node("pdf_extract", pdf_extract_node)
        graph.add_node("answer", answer_node)
        graph.add_node("eval", eval_node)
        graph.add_node("citation", citation_node)
        graph.add_node("save", save_node)

        graph.set_entry_point("memory")
        graph.add_edge("memory", "router")
        graph.add_conditional_edges(
            "router",
            route_decision,
            {"retrieve": "retrieve", "skip": "skip", "pdf_extract": "pdf_extract"},
        )

        graph.add_edge("retrieve", "answer")
        graph.add_edge("skip", "answer")
        graph.add_edge("pdf_extract", "answer")

        graph.add_edge("answer", "eval")
        graph.add_conditional_edges("eval", eval_decision, {"answer": "answer", "citation": "citation"})
        graph.add_edge("citation", "save")
        graph.add_edge("save", END)

        return graph.compile(checkpointer=MemorySaver())

    def ask(
        self,
        question: str,
        thread_id: str = "default",
        pdf_path: Optional[str] = None,
        paper_name: Optional[str] = None,
    ) -> ResearchPaperState:
        config = {"configurable": {"thread_id": thread_id}}
        payload: ResearchPaperState = {"question": question, "eval_retries": 0}
        if pdf_path:
            payload["pdf_path"] = pdf_path
        if paper_name:
            payload["paper_name"] = paper_name
        return self.app.invoke(payload, config=config)


if __name__ == "__main__":
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is missing. Add it to your environment or .env file.")

    agent = ResearchPaperQAAgent()
    demo_question = "What is the main contribution discussed in the indexed research content?"
    result = agent.ask(demo_question, thread_id="demo")
    print("Question:", demo_question)
    print("Answer:", result.get("answer", ""))
    print("Sources:", result.get("sources", []))
