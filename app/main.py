import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.documents import router as documents_router
from app.api.query import router as query_router
from app.core.config import get_settings
from app.api.chat import router as chat_router
from app.api.stream import router as stream_router
from app.api.evaluate import router as evaluate_router

settings = get_settings()

# Set LangSmith env vars
os.environ["LANGCHAIN_TRACING_V2"] = settings.langsmith_tracing
os.environ["LANGCHAIN_ENDPOINT"] = settings.langsmith_endpoint
os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project

app = FastAPI(
    title="DocMind API",
    description="Industry-level multi-document RAG agent",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router, prefix="/api/documents", tags=["documents"])
app.include_router(query_router, prefix="/api/query", tags=["query"])
app.include_router(chat_router, prefix="/api/chat", tags=["chat"])
app.include_router(stream_router, prefix="/api/stream", tags=["stream"])
app.include_router(evaluate_router, prefix="/api/evaluate", tags=["evaluate"])


@app.get("/")
async def root():
    return {
        "status": "DocMind API running",
        "version": "1.0.0",
        "index": settings.pinecone_index_name,
    }

@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.on_event("startup")
async def startup_event():
    """Rebuild BM25 index from Supabase on every server start."""
    from app.services.database import get_chunks_for_bm25
    from app.services.retriever import retriever

    chunks = get_chunks_for_bm25()
    if chunks:
        retriever.bm25_chunks = chunks
        retriever.build_bm25_index(chunks)
        print(f"✓ BM25 index rebuilt from Supabase: {len(chunks)} chunks")
    else:
        print("ℹ️  No chunks in Supabase yet — upload a document to begin")
