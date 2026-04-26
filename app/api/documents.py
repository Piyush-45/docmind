import os
import tempfile
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from app.services.document_processor import DocumentProcessor
from app.services.chunker import SemanticChunker
from app.services.embeddings import upsert_chunks
from app.services.database import save_document, delete_document_db, delete_chunks_for_doc
from app.core.config import get_settings

router = APIRouter()
settings = get_settings()
processor = DocumentProcessor()
chunker = SemanticChunker(
    max_chunk_size=settings.chunk_size,
    overlap_sentences=2,
)

uploaded_docs: dict = {}

@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF, process it, chunk it semantically,
    embed it, and store in Pinecone.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files supported today")

    try:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        # Process PDF
        doc = processor.process_pdf(tmp_path, filename=file.filename)
        print(f"Processed: {doc.filename} — {doc.page_count} pages, {doc.metadata['word_count']} words")

        # Chunk semantically
        chunks = chunker.chunk(doc.text, doc_metadata={
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "page_count": doc.page_count,
        })
        print(f"Created {len(chunks)} chunks")
        save_document(
            doc_id=doc.doc_id,
            filename=doc.filename,
            page_count=doc.page_count,
            chunk_count=len(chunks),
            word_count=doc.metadata["word_count"],
        )

        # Embed and store
        vectors_stored = upsert_chunks(chunks, doc.doc_id)
        print(f"Stored {vectors_stored} vectors in Pinecone")

        # Track in memory
        uploaded_docs[doc.doc_id] = {
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "page_count": doc.page_count,
            "chunk_count": len(chunks),
            "word_count": doc.metadata["word_count"],
        }

        # Cleanup temp file
        os.unlink(tmp_path)

        return JSONResponse({
            "success": True,
            "doc_id": doc.doc_id,
            "filename": doc.filename,
            "pages": doc.page_count,
            "chunks": len(chunks),
            "vectors_stored": vectors_stored,
            "message": f"Successfully processed and indexed {file.filename}",
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/list")
async def list_documents():
    """List all uploaded documents."""
    return JSONResponse({"documents": list(uploaded_docs.values())})


@router.delete("/{doc_id}")
async def delete_document_endpoint(doc_id: str):
    """Delete a document and its vectors."""
    from app.services.embeddings import delete_document

    # Remove from Pinecone
    delete_document(doc_id)

    # Remove from Supabase
    delete_document_db(doc_id)
    delete_chunks_for_doc(doc_id)

    # Remove from memory if present
    uploaded_docs.pop(doc_id, None)

    return JSONResponse({"success": True, "message": f"Deleted {doc_id}"})
