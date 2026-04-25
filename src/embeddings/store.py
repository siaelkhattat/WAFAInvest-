# src/embeddings/store.py

import uuid
from pathlib import Path
from langchain_core.documents import Document
from langchain_chroma import Chroma
from .embedder import load_embedding_model

# ── Absolute path — works regardless of where script is launched from ──
CHROMA_PERSIST_DIR = str(Path(__file__).resolve().parent.parent.parent / "data" / "chroma_db")
COLLECTION_NAME    = "wafainvest_rag"


def get_vectorstore(embedding_model=None) -> Chroma:
    Path(CHROMA_PERSIST_DIR).mkdir(parents=True, exist_ok=True)

    if embedding_model is None:
        embedding_model = load_embedding_model()

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    return vectorstore


def insert_documents(
    documents: list[Document],
    embedding_model=None,
    batch_size: int = 64,
) -> Chroma:
    if embedding_model is None:
        embedding_model = load_embedding_model()

    vectorstore = get_vectorstore(embedding_model)

    ids = []
    for i, doc in enumerate(documents):
        source   = doc.metadata.get("source", "unknown")
        title    = doc.metadata.get("title", "notitle")[:30]
        position = doc.metadata.get("page_number", i)
        sub      = doc.metadata.get("sub_chunk", 0)
        stable_id = f"{source}__{title}__{position}__{sub}__{i}"
        stable_id = stable_id.replace(" ", "_")[:512]
        ids.append(stable_id)

    total = len(documents)
    print(f"\nInsertion de {total} chunks dans ChromaDB...")
    print(f"Persist dir : {CHROMA_PERSIST_DIR}")

    for start in range(0, total, batch_size):
        end        = min(start + batch_size, total)
        batch_docs = documents[start:end]
        batch_ids  = ids[start:end]
        vectorstore.add_documents(documents=batch_docs, ids=batch_ids)
        print(f"  Batch {start}–{end} / {total} inséré")

    print(f"✓ {total} chunks indexés → {CHROMA_PERSIST_DIR}")
    return vectorstore


def similarity_search(
    query: str,
    vectorstore: Chroma,
    k: int = 20,
    filter_source: str   = None,
    filter_doc_type: str = None,
) -> list[Document]:
    where_filter = None
    if filter_source and filter_doc_type:
        where_filter = {
            "$and": [
                {"source":   {"$eq": filter_source}},
                {"doc_type": {"$eq": filter_doc_type}},
            ]
        }
    elif filter_source:
        where_filter = {"source": {"$eq": filter_source}}
    elif filter_doc_type:
        where_filter = {"doc_type": {"$eq": filter_doc_type}}

    results = vectorstore.similarity_search(
        query=query,
        k=k,
        filter=where_filter,
    )
    return results


def collection_stats(vectorstore: Chroma) -> dict:
    collection = vectorstore._collection
    count      = collection.count()
    all_meta   = collection.get(include=["metadatas"])["metadatas"]

    sources   = {}
    doc_types = {}
    for meta in all_meta:
        src = meta.get("source", "unknown")
        dt  = meta.get("doc_type", "unknown")
        sources[src]  = sources.get(src, 0) + 1
        doc_types[dt] = doc_types.get(dt, 0) + 1

    return {
        "total_chunks": count,
        "by_source":    sources,
        "by_doc_type":  doc_types,
    }