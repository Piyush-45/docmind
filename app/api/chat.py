from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
from app.services.agent import agent

router = APIRouter()


class ChatRequest(BaseModel):
    question: str
    doc_ids: Optional[List[str]] = None


@router.post("/")
async def chat(request: ChatRequest):
    """
    Full agent endpoint.
    Plan → Retrieve → Grade → Generate → Ground → Response.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        initial_state = {
            "question": request.question,
            "doc_ids": request.doc_ids,
            "sub_queries": [],
            "chunks": [],
            "chunks_sufficient": False,
            "retry_count": 0,
            "answer": "",
            "citations": [],
            "confidence": "MEDIUM",
            "grounded": True,
            "final_response": {},
        }

        result = await agent.ainvoke(initial_state)
        return JSONResponse(result["final_response"])

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
