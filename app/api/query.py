from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from app.services.retriever import retriever

router = APIRouter()


class QueryRequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None
    top_k: int = 5


@router.post("/")
async def query_documents(request: QueryRequest):
    """
    Hybrid retrieval endpoint.
    Takes a question, returns the most relevant chunks
    after dense search + BM25 + RRF + Cohere reranking.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if not retriever.bm25_chunks and not request.doc_ids:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed yet. Upload a document first."
        )

    try:
        results = retriever.retrieve(
            query=request.question,
            doc_ids=request.doc_ids,
            top_k=request.top_k,
        )

        return JSONResponse({
            "question": request.question,
            "results_count": len(results),
            "results": [
                {
                    "rank": chunk.final_rank,
                    "text": chunk.text,
                    "filename": chunk.filename,
                    "chunk_index": chunk.chunk_index,
                    "rerank_score": round(chunk.rerank_score, 4),
                    "dense_score": round(chunk.dense_score, 4),
                    "sparse_score": round(chunk.sparse_score, 4),
                    "fused_score": round(chunk.fused_score, 6),
                }
                for chunk in results
            ],
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
