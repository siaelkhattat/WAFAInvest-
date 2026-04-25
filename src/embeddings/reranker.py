# src/embeddings/reranker.py

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder


def load_reranker() -> CrossEncoder:
    """
    Lightweight reranker — 90MB vs 2.27GB for bge-reranker-v2-m3.
    Good enough for prototyping and testing.
    Switch back to 'BAAI/bge-reranker-v2-m3' for production.
    """
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        max_length=512,
    )


def rerank(
    query: str,
    documents: list[Document],
    reranker: CrossEncoder,
    top_k: int = 5,
) -> list[Document]:
    if not documents:
        return []

    pairs  = [(query, doc.page_content) for doc in documents]
    scores = reranker.predict(pairs)

    scored_docs = sorted(
        zip(scores, documents),
        key=lambda x: x[0],
        reverse=True,
    )

    top_docs = []
    for score, doc in scored_docs[:top_k]:
        doc.metadata["rerank_score"] = round(float(score), 4)
        top_docs.append(doc)

    return top_docs