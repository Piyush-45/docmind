from supabase import create_client, Client
from app.core.config import get_settings
from typing import List, Dict, Optional
import json

settings = get_settings()

# Init Supabase client
supabase: Client = create_client(
    settings.supabase_url,
    settings.supabase_key,
)


# ── DOCUMENTS ──────────────────────────────────────────────────────────

def save_document(doc_id: str, filename: str, page_count: int, chunk_count: int, word_count: int):
    """Save document metadata to Supabase."""
    supabase.table("documents").upsert({
        "doc_id":      doc_id,
        "filename":    filename,
        "page_count":  page_count,
        "chunk_count": chunk_count,
        "word_count":  word_count,
    }).execute()
    print(f"✓ Saved document to Supabase: {filename}")


def get_all_documents() -> List[Dict]:
    """Fetch all documents from Supabase."""
    response = supabase.table("documents").select("*").order("uploaded_at", desc=True).execute()
    return response.data or []


def delete_document_db(doc_id: str):
    """Delete document and its chunks (cascades automatically)."""
    supabase.table("documents").delete().eq("doc_id", doc_id).execute()
    print(f"✓ Deleted document from Supabase: {doc_id}")


# ── CHUNKS ─────────────────────────────────────────────────────────────

def save_chunks(chunks_data: List[Dict]):
    """
    Save chunks to Supabase for BM25 persistence.
    chunks_data is list of dicts with: doc_id, chunk_index, text, filename, word_count, has_header
    """
    if not chunks_data:
        return

    # Upsert in batches of 100
    batch_size = 100
    for i in range(0, len(chunks_data), batch_size):
        batch = chunks_data[i:i + batch_size]
        supabase.table("chunks").upsert(batch).execute()

    print(f"✓ Saved {len(chunks_data)} chunks to Supabase")


def get_chunks_for_bm25() -> List[Dict]:
    """
    Load all chunks from Supabase to rebuild BM25 index on startup.
    Returns list of dicts matching what BM25 expects.
    """
    response = supabase.table("chunks").select(
        "doc_id, chunk_index, text, filename"
    ).order("doc_id").order("chunk_index").execute()

    return response.data or []


def delete_chunks_for_doc(doc_id: str):
    """Delete all chunks for a document."""
    supabase.table("chunks").delete().eq("doc_id", doc_id).execute()
    print(f"✓ Deleted chunks from Supabase: {doc_id}")


# ── EVALUATIONS ────────────────────────────────────────────────────────

def save_evaluation(
    question: str,
    answer: str,
    faithfulness: float,
    answer_relevancy: float,
    context_precision: float,
    overall: float,
    verdict: str,
    doc_id: Optional[str] = None,
):
    """Save evaluation result to Supabase."""
    supabase.table("evaluations").insert({
        "doc_id":             doc_id,
        "question":           question,
        "answer":             answer[:2000],  # truncate for storage
        "faithfulness":       faithfulness,
        "answer_relevancy":   answer_relevancy,
        "context_precision":  context_precision,
        "overall":            overall,
        "verdict":            verdict,
    }).execute()
