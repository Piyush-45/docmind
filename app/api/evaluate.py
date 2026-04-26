from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from app.services.retriever import retriever
from app.services.evaluator import evaluate_response
from app.core.config import get_settings
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

router = APIRouter()
settings = get_settings()

llm = ChatOpenAI(
    model=settings.llm_model,
    api_key=settings.openai_api_key,
    temperature=0,
)


class EvalRequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None


class BenchmarkRequest(BaseModel):
    questions: List[str]
    doc_ids: Optional[List[str]] = None


@router.post("/single")
async def evaluate_single(request: EvalRequest):
    """
    Run a single Q&A through full RAGAS evaluation.
    Returns answer + faithfulness, relevancy, precision scores.
    """
    try:
        # Retrieve
        chunks = retriever.retrieve(
            query=request.question,
            doc_ids=request.doc_ids,
            top_k=5,
        )

        if not chunks:
            raise HTTPException(status_code=400, detail="No chunks retrieved")

        # Generate answer
        context = "\n\n".join([
            f"[Source {i+1}]: {c.text}" for i, c in enumerate(chunks[:5])
        ])

        response = llm.invoke([
            SystemMessage(content="Answer based only on provided sources. Cite with [Source N]."),
            HumanMessage(content=f"Question: {request.question}\n\nSources:\n{context}"),
        ])
        answer = response.content

        # Evaluate
        contexts = [c.text for c in chunks]
        rerank_scores = [c.rerank_score for c in chunks]

        scores = evaluate_response(
            question=request.question,
            answer=answer,
            contexts=contexts,
            rerank_scores=rerank_scores,
        )

        return JSONResponse({
            "question": request.question,
            "answer": answer,
            "scores": {
                "faithfulness":      scores.faithfulness,
                "answer_relevancy":  scores.answer_relevancy,
                "context_precision": scores.context_precision,
                "overall":           scores.overall,
                "verdict":           scores.verdict,
            },
            "chunks_used": len(chunks),
            "top_rerank_score": round(max(rerank_scores), 4) if rerank_scores else 0,
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/benchmark")
async def run_benchmark(request: BenchmarkRequest):
    """
    Run a full benchmark across multiple questions.
    Returns aggregate scores — the numbers you show clients.
    """
    if not request.questions:
        raise HTTPException(status_code=400, detail="No questions provided")

    results = []
    total_faith = 0
    total_relev = 0
    total_prec  = 0

    for question in request.questions:
        try:
            chunks = retriever.retrieve(
                query=question,
                doc_ids=request.doc_ids,
                top_k=5,
            )

            if not chunks:
                continue

            context = "\n\n".join([
                f"[Source {i+1}]: {c.text}" for i, c in enumerate(chunks[:5])
            ])

            response = llm.invoke([
                SystemMessage(content="Answer based only on provided sources. Cite with [Source N]."),
                HumanMessage(content=f"Question: {question}\n\nSources:\n{context}"),
            ])

            scores = evaluate_response(
                question=question,
                answer=response.content,
                contexts=[c.text for c in chunks],
                rerank_scores=[c.rerank_score for c in chunks],
            )

            results.append({
                "question": question,
                "faithfulness":      scores.faithfulness,
                "answer_relevancy":  scores.answer_relevancy,
                "context_precision": scores.context_precision,
                "overall":           scores.overall,
                "verdict":           scores.verdict,
            })

            total_faith += scores.faithfulness
            total_relev += scores.answer_relevancy
            total_prec  += scores.context_precision

        except Exception as e:
            results.append({"question": question, "error": str(e)})

    n = len([r for r in results if "error" not in r])
    if n == 0:
        raise HTTPException(status_code=500, detail="All evaluations failed")

    aggregate = {
        "faithfulness":      round(total_faith / n, 3),
        "answer_relevancy":  round(total_relev / n, 3),
        "context_precision": round(total_prec  / n, 3),
        "overall":           round((total_faith + total_relev + total_prec) / (n * 3), 3),
        "questions_tested":  n,
        "verdict": "EXCELLENT" if (total_faith + total_relev + total_prec) / (n * 3) >= 0.85
                   else "GOOD" if (total_faith + total_relev + total_prec) / (n * 3) >= 0.70
                   else "FAIR",
    }

    return JSONResponse({
        "aggregate": aggregate,
        "results": results,
    })
