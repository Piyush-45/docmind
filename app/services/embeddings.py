import os
from typing import List
from openai import OpenAI
from pinecone import Pinecone
from app.core.config import get_settings
from app.services.chunker import Chunk

settings = get_settings()

# Init clients
openai_client = OpenAI(api_key=settings.openai_api_key)
pc = Pinecone(api_key=settings.pinecone_api_key)
index = pc.Index(settings.pinecone_index_name)

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a batch of texts using text-embedding-3-large."""
    response = openai_client.embeddings.create(
        model=settings.embedding_model,
        input=texts,
    )
    return [item.embedding for item in response.data]

def upsert_chunks(chunks: List[Chunk], doc_id: str) -> int:
    """
    Embed chunks and upsert into Pinecone.
    Returns number of vectors stored.
    """
    if not chunks:
        return 0

    # Batch embed — OpenAI allows up to 2048 inputs per request
    batch_size = 100
    total_upserted = 0

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [chunk.text for chunk in batch]

        embeddings = embed_texts(texts)

        vectors = []
        for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
            vector_id = f"{doc_id}_{chunk.chunk_index}"

            # Pinecone metadata must be flat key-value
            metadata = {
                "doc_id": doc_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text[:2000],
                "filename": chunk.metadata.get("filename", ""),
                "word_count": chunk.metadata.get("word_count", 0),
                "has_header": chunk.metadata.get("has_header", False),
            }

            vectors.append({
                "id": vector_id,
                "values": embedding,
                "metadata": metadata,
            })

        index.upsert(vectors=vectors)
        total_upserted += len(vectors)
        print(f"Upserted batch {i // batch_size + 1}: {len(vectors)} vectors")
        # Feed chunks into BM25 index for sparse retrieval
    from app.services.retriever import retriever
    from app.services.database import save_chunks

    bm25_chunks = [
        {
            "text": chunk.text,
            "doc_id": doc_id,
            "filename": chunk.metadata.get("filename", ""),
            "chunk_index": chunk.chunk_index,
            "word_count":  chunk.metadata.get("word_count", 0),
            "has_header":  chunk.metadata.get("has_header", False),
        }
        for chunk in chunks
    ]
    save_chunks(bm25_chunks)

    existing = [c for c in retriever.bm25_chunks if c.get("doc_id") != doc_id]
    retriever.bm25_chunks = existing + bm25_chunks
    retriever.build_bm25_index(retriever.bm25_chunks)

    return total_upserted



def delete_document(doc_id: str) -> None:
    """Delete all vectors for a document from Pinecone."""
    index.delete(filter={"doc_id": {"$eq": doc_id}})
    print(f"Deleted vectors for doc_id: {doc_id}")
