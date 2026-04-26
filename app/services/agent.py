import os
from typing import List, Optional, TypedDict, Annotated
from dataclasses import dataclass
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from app.core.config import get_settings
from app.services.retriever import retriever, RetrievedChunk

settings = get_settings()

llm = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.openai_api_key,
    temperature=0,
    streaming=True,
)

llm_json = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.openai_api_key,
    temperature=0,
)


# ── STATE ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str
    doc_ids: Optional[List[str]]
    sub_queries: List[str]
    chunks: List[dict]
    chunks_sufficient: bool
    retry_count: int
    answer: str
    citations: List[dict]
    confidence: str
    grounded: bool
    final_response: dict


# ── NODES ──────────────────────────────────────────────────────────────

def plan_node(state: AgentState) -> AgentState:
    """
    Decompose complex questions into sub-queries.
    Simple questions stay as-is.
    Multi-part questions get split for better retrieval coverage.
    """
    question = state["question"]
    print(f"\n📋 PLAN: '{question}'")

    prompt = f"""You are a query decomposition expert.
Given a user question, decide if it needs to be broken into sub-queries for better document retrieval.

Rules:
- Simple factual questions: return as single query
- Multi-part questions: split into 2-3 focused sub-queries
- Each sub-query should be self-contained and retrievable independently

Question: {question}

Respond with JSON only:
{{"sub_queries": ["query1", "query2"]}}

If the question is simple, return a single item list.
"""
    response = llm_json.invoke([HumanMessage(content=prompt)])

    import json
    try:
        content = response.content.strip()
        # Strip markdown if present
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
        sub_queries = parsed.get("sub_queries", [question])
    except Exception:
        sub_queries = [question]

    print(f"  Sub-queries: {sub_queries}")
    return {**state, "sub_queries": sub_queries}


def retrieve_node(state: AgentState) -> AgentState:
    """
    Run hybrid retrieval for each sub-query.
    Merge and deduplicate results.
    """
    print(f"\n🔍 RETRIEVE: {len(state['sub_queries'])} queries")

    all_chunks = []
    seen_ids = set()

    for query in state["sub_queries"]:
        results = retriever.retrieve(
            query=query,
            doc_ids=state.get("doc_ids"),
            top_k=5,
        )
        for chunk in results:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append({
                    "text": chunk.text,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "doc_id": chunk.doc_id,
                    "rerank_score": chunk.rerank_score,
                })

    # Sort by rerank score
    all_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    print(f"  Retrieved {len(all_chunks)} unique chunks")
    return {**state, "chunks": all_chunks}


def grade_node(state: AgentState) -> AgentState:
    """
    Grade whether retrieved chunks are sufficient to answer the question.
    If not — we'll retry with a refined query.
    """
    print(f"\n⚖️  GRADE: {len(state['chunks'])} chunks")

    if not state["chunks"]:
        return {**state, "chunks_sufficient": False}

    # Check if top chunks have meaningful rerank scores
    top_score = state["chunks"][0]["rerank_score"] if state["chunks"] else 0

    # Build context for grading
    context = "\n\n".join([
        f"[Chunk {i+1}]: {c['text'][:500]}"
        for i, c in enumerate(state["chunks"][:5])
    ])

    prompt = f"""You are evaluating whether retrieved document chunks are sufficient to answer a question.

Question: {state['question']}

Retrieved chunks:
{context}

Is there enough information in these chunks to give a meaningful answer?
Respond with JSON only: {{"sufficient": true/false, "reason": "brief reason"}}
"""
    response = llm_json.invoke([HumanMessage(content=prompt)])

    import json
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
        sufficient = parsed.get("sufficient", top_score > 0.05)
        print(f"  Sufficient: {sufficient} — {parsed.get('reason', '')}")
    except Exception:
        sufficient = top_score > 0.05

    return {**state, "chunks_sufficient": sufficient}


def refine_retrieve_node(state: AgentState) -> AgentState:
    """
    When chunks aren't sufficient, refine the query and try again.
    Uses different phrasing to catch what the first retrieval missed.
    """
    print(f"\n🔄 REFINE RETRIEVE (attempt {state['retry_count'] + 1})")

    prompt = f"""The initial retrieval for this question didn't find sufficient information.
Create 2 alternative phrasings that might find the answer in a legal document.

Original question: {state['question']}

Respond with JSON only: {{"refined_queries": ["query1", "query2"]}}
"""
    response = llm_json.invoke([HumanMessage(content=prompt)])

    import json
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
        refined = parsed.get("refined_queries", state["sub_queries"])
    except Exception:
        refined = state["sub_queries"]

    print(f"  Refined queries: {refined}")

    # Run retrieval with refined queries
    all_chunks = list(state["chunks"])  # keep existing
    seen_ids = {f"{c['doc_id']}_{c['chunk_index']}" for c in all_chunks}

    for query in refined:
        results = retriever.retrieve(
            query=query,
            doc_ids=state.get("doc_ids"),
            top_k=5,
        )
        for chunk in results:
            chunk_id = f"{chunk.doc_id}_{chunk.chunk_index}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                all_chunks.append({
                    "text": chunk.text,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "doc_id": chunk.doc_id,
                    "rerank_score": chunk.rerank_score,
                })

    all_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    return {
        **state,
        "chunks": all_chunks,
        "chunks_sufficient": True,  # proceed regardless after retry
        "retry_count": state["retry_count"] + 1,
    }


def generate_node(state: AgentState) -> AgentState:
    """
    Generate the final answer using retrieved chunks.
    Produces structured response with citations and confidence.
    """
    print(f"\n✍️  GENERATE")

    # Build context with source labels
    useful_chunks = [c for c in state["chunks"] if c["rerank_score"] > 0.001]
    if not useful_chunks:
       useful_chunks = state["chunks"][:3]
    context_parts = []
    for i, chunk in enumerate(useful_chunks[:6]):

        context_parts.append(
            f"[Source {i+1} — {chunk['filename']}, chunk {chunk['chunk_index']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system = """You are a precise document analysis assistant.
Your job is to answer questions based ONLY on the provided document excerpts.

Rules:
- Answer only from the provided sources — never from general knowledge
- Cite specific sources using [Source N] notation inline
- If information is partially available, say what you found and what's missing
- Be concise but complete — don't pad the answer
- Use the exact language from the document where possible for accuracy
"""

    prompt = f"""Question: {state['question']}

Document excerpts:
{context}

Provide a clear answer with inline citations [Source N].
Then list the specific sources used.
"""

    response = llm_json.invoke([
        SystemMessage(content=system),
        HumanMessage(content=prompt),
    ])

    answer = response.content

    # Extract citations from chunks actually referenced
    citations = []
    for i, chunk in enumerate(useful_chunks[:6]):
        if f"[Source {i+1}]" in answer:
            citations.append({
                "source_num": i + 1,
                "filename": chunk["filename"],
                "chunk_index": chunk["chunk_index"],
                "excerpt": chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"],
                "rerank_score": round(chunk["rerank_score"], 4),
            })

    print(f"  Generated answer ({len(answer)} chars), {len(citations)} citations")
    return {**state, "answer": answer, "citations": citations}


def ground_node(state: AgentState) -> AgentState:
    """
    Hallucination check — verify the answer is actually supported by sources.
    This is what separates DocMind from basic RAG.
    """
    print(f"\n🔒 GROUND CHECK")
    all_scores = [c["rerank_score"] for c in state["chunks"]]
    if all_scores and max(all_scores) < 0.05:
        print("  All rerank scores are weak → forcing LOW confidence")
        return {**state, "grounded": False, "confidence": "LOW"}


    context = "\n\n".join([
        c["text"] for c in state["chunks"][:5]
    ])

    prompt = f"""You are a hallucination detector for RAG systems.

Check if this answer is fully supported by the source documents provided.

Answer: {state['answer'][:1000]}

Source documents:
{context[:3000]}

Respond with JSON only:
{{
  "grounded": true/false,
  "confidence": "HIGH" | "MEDIUM" | "LOW",
  "unsupported_claims": ["claim1", "claim2"]
}}

- HIGH: answer is directly and clearly supported
- MEDIUM: answer is mostly supported, minor inference involved
- LOW: significant claims lack source support
"""
    response = llm_json.invoke([HumanMessage(content=prompt)])

    import json
    try:
        content = response.content.strip()
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        parsed = json.loads(content)
        grounded = parsed.get("grounded", True)
        confidence = parsed.get("confidence", "MEDIUM")
        unsupported = parsed.get("unsupported_claims", [])
        print(f"  Grounded: {grounded}, Confidence: {confidence}")
        if unsupported:
            print(f"  Unsupported claims: {unsupported}")
    except Exception:
        grounded = True
        confidence = "MEDIUM"

    return {**state, "grounded": grounded, "confidence": confidence}


def build_response_node(state: AgentState) -> AgentState:
    """
    Assemble the final response object.
    """
    if not state["grounded"] and state["confidence"] == "LOW":
        final = {
            "answer": "The documents don't contain sufficient information to answer this question confidently. " + state["answer"],
            "citations": state["citations"],
            "confidence": "LOW",
            "grounded": False,
            "chunks_searched": len(state["chunks"]),
        }
    else:
        final = {
            "answer": state["answer"],
            "citations": state["citations"],
            "confidence": state["confidence"],
            "grounded": state["grounded"],
            "chunks_searched": len(state["chunks"]),
        }

    return {**state, "final_response": final}


# ── ROUTING ────────────────────────────────────────────────────────────

def should_retry(state: AgentState) -> str:
    """Route: retry retrieval or proceed to generate."""
    if not state["chunks_sufficient"] and state["retry_count"] < 1:
        return "refine"
    return "generate"


def should_ground(state: AgentState) -> str:
    """Route: always ground check."""
    return "ground"


# ── BUILD GRAPH ────────────────────────────────────────────────────────

def build_agent():
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("plan",            plan_node)
    graph.add_node("retrieve",        retrieve_node)
    graph.add_node("grade",           grade_node)
    graph.add_node("refine_retrieve", refine_retrieve_node)
    graph.add_node("generate",        generate_node)
    graph.add_node("ground",          ground_node)
    graph.add_node("build_response",  build_response_node)

    # Entry
    graph.set_entry_point("plan")

    # Edges
    graph.add_edge("plan",     "retrieve")
    graph.add_edge("retrieve", "grade")

    # Conditional: retry or generate
    graph.add_conditional_edges(
        "grade",
        should_retry,
        {"refine": "refine_retrieve", "generate": "generate"},
    )

    graph.add_edge("refine_retrieve", "generate")
    graph.add_edge("generate",        "ground")
    graph.add_edge("ground",          "build_response")
    graph.add_edge("build_response",  END)

    return graph.compile()


# Singleton
agent = build_agent()
