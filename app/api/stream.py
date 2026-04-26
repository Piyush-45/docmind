import json
import asyncio
from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional, AsyncGenerator
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import get_settings
from app.services.retriever import retriever
from collections import defaultdict

from fastapi.responses import StreamingResponse, JSONResponse
session_question_counts: dict = defaultdict(int)
MAX_QUESTIONS_PER_SESSION = 3

router = APIRouter()
settings = get_settings()


class StreamRequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None
    session_id: Optional[str] = None


def sse_event(event: str, data: dict) -> str:
    """Format a server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def run_streaming_agent(
    question: str,
    doc_ids: Optional[List[str]] = None
) -> AsyncGenerator[str, None]:
    """
    Full agent pipeline with streaming status events.
    Yields SSE events at each stage so the frontend
    can show real-time progress.
    """

    # ── STAGE 1: PLAN ──────────────────────────────────────────────────
    yield sse_event("status", {
        "stage": "plan",
        "message": "Planning query...",
        "icon": "📋"
    })
    await asyncio.sleep(0)  # allow event loop to flush

    llm_json = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=0,
    )

    plan_prompt = f"""Decompose this question into sub-queries if needed for document retrieval.
Simple questions: return as single query.
Complex/multi-part: split into 2-3 focused sub-queries.

Question: {question}

Respond with JSON only: {{"sub_queries": ["query1"]}}"""

    plan_response = llm_json.invoke([HumanMessage(content=plan_prompt)])
    try:
        content = plan_response.content.strip()
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        sub_queries = json.loads(content).get("sub_queries", [question])
    except Exception:
        sub_queries = [question]

    yield sse_event("plan", {
        "sub_queries": sub_queries,
        "message": f"Query decomposed into {len(sub_queries)} search(es)"
    })

    # ── STAGE 2: RETRIEVE ──────────────────────────────────────────────
    yield sse_event("status", {
        "stage": "retrieve",
        "message": f"Searching documents...",
        "icon": "🔍"
    })
    await asyncio.sleep(0)

    all_chunks = []
    seen_ids = set()

    for i, query in enumerate(sub_queries):
        yield sse_event("status", {
            "stage": "retrieve",
            "message": f"Running search {i+1}/{len(sub_queries)}: '{query[:60]}...' " if len(query) > 60 else f"Running search {i+1}/{len(sub_queries)}: '{query}'",
            "icon": "🔍"
        })
        await asyncio.sleep(0)

        results = retriever.retrieve(
            query=query,
            doc_ids=doc_ids,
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

    # Filter to useful chunks
    useful_chunks = [c for c in all_chunks if c["rerank_score"] > 0.001]
    if not useful_chunks:
        useful_chunks = all_chunks[:3]

    top_score = max((c["rerank_score"] for c in all_chunks), default=0)

    yield sse_event("retrieve", {
        "chunks_found": len(all_chunks),
        "useful_chunks": len(useful_chunks),
        "top_score": round(top_score, 4),
        "message": f"Found {len(useful_chunks)} relevant chunks (best score: {round(top_score, 3)})"
    })

    # ── STAGE 3: GRADE ─────────────────────────────────────────────────
    yield sse_event("status", {
        "stage": "grade",
        "message": "Evaluating relevance...",
        "icon": "⚖️"
    })
    await asyncio.sleep(0)

    # Fast grade based on scores — no extra LLM call needed
    if top_score < 0.05:
        yield sse_event("grade", {
            "sufficient": False,
            "message": "Chunks have low relevance — document may not contain this information"
        })
        # Still generate — will produce honest "not found" answer
    else:
        yield sse_event("grade", {
            "sufficient": True,
            "message": f"Chunks are relevant — proceeding to generate"
        })

    # ── STAGE 4: GENERATE (streaming) ──────────────────────────────────
    yield sse_event("status", {
        "stage": "generate",
        "message": "Generating answer...",
        "icon": "✍️"
    })
    await asyncio.sleep(0)

    # Build context
    context_parts = []
    for i, chunk in enumerate(useful_chunks[:6]):
        context_parts.append(
            f"[Source {i+1} — {chunk['filename']}, chunk {chunk['chunk_index']}]\n{chunk['text']}"
        )
    context = "\n\n---\n\n".join(context_parts)

    system = """You are a precise document analysis assistant.
Answer questions based ONLY on provided document excerpts.
Cite sources inline using [Source N] notation.
If information is partial, say what you found and what's missing.
Be concise but complete."""

    prompt = f"""Question: {question}

Document excerpts:
{context}

Provide a clear answer with inline citations [Source N].
List sources used at the end."""

    # Stream the LLM response token by token
    llm_stream = ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_api_key,
        temperature=0,
        streaming=True,
    )

    full_answer = ""
    async for chunk in llm_stream.astream([
        SystemMessage(content=system),
        HumanMessage(content=prompt),
    ]):
        token = chunk.content
        if token:
            full_answer += token
            yield sse_event("token", {"text": token})

    yield sse_event("answer_complete", {
        "message": "Answer generated"
    })

    # ── STAGE 5: GROUND CHECK ──────────────────────────────────────────
    yield sse_event("status", {
        "stage": "ground",
        "message": "Verifying sources...",
        "icon": "🔒"
    })
    await asyncio.sleep(0)

    # Fast ground check based on scores
    if top_score < 0.05:
        grounded = False
        confidence = "LOW"
    elif top_score > 0.3:
        grounded = True
        confidence = "HIGH"
    else:
        grounded = True
        confidence = "MEDIUM"

    # Build citations
    citations = []
    for i, chunk in enumerate(useful_chunks[:6]):
        if f"[Source {i+1}]" in full_answer:
            citations.append({
                "source_num": i + 1,
                "filename": chunk["filename"],
                "chunk_index": chunk["chunk_index"],
                "excerpt": chunk["text"][:300] + "..." if len(chunk["text"]) > 300 else chunk["text"],
                "rerank_score": round(chunk["rerank_score"], 4),
            })

    # ── FINAL RESPONSE ─────────────────────────────────────────────────
    final = {
        "answer": full_answer,
        "citations": citations,
        "confidence": confidence,
        "grounded": grounded,
        "chunks_searched": len(all_chunks),
        "question": question,
    }

    yield sse_event("done", final)


@router.post("/")
async def stream_chat(request: StreamRequest):
    """
    Streaming chat endpoint using Server-Sent Events.
    Frontend receives real-time events:
    - status: stage updates with icon and message
    - plan: sub-queries generated
    - retrieve: chunks found
    - grade: relevance verdict
    - token: one token of the answer at a time
    - answer_complete: answer finished streaming
    - done: final response with citations and confidence
    """
    session_id = request.session_id or "anonymous"
    if session_question_counts[session_id] >= MAX_QUESTIONS_PER_SESSION:
        return JSONResponse(
            {"error": "Demo limit reached. Contact hello@piyushtyagi.work to discuss your project."},
            status_code=429
        )
    session_question_counts[session_id] += 1

    async def generate():
        async for event in run_streaming_agent(
            question=request.question,
            doc_ids=request.doc_ids,
        ):
            yield event

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        }
    )
