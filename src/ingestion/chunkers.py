# src/ingestion/chunkers.py

import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings  # ← fixed import

# Small fast model used only during chunking
# (not the same as the E5 model used for final embeddings)
_chunking_embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)


# ──────────────────────────────────────────────
# Safe semantic split with fallback
# ──────────────────────────────────────────────

def _safe_semantic_split(
    text: str,
    threshold_type: str,
    threshold_amount: float,
) -> list[str]:
    """
    Attempts SemanticChunker. Falls back to RecursiveCharacterTextSplitter
    if the text is too short or has fewer than 2 detectable sentences
    (SemanticChunker returns [] in that case — no error raised).
    """
    if not text or len(text.strip()) < 100:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=80
        )
        result = splitter.split_text(text)
        return result if result else [text]

    try:
        semantic_splitter = SemanticChunker(
            embeddings=_chunking_embeddings,
            breakpoint_threshold_type=threshold_type,
            breakpoint_threshold_amount=threshold_amount,
        )
        chunks = semantic_splitter.split_text(text)
        if not chunks:
            raise ValueError("SemanticChunker returned empty list")
        return chunks
    except Exception:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=700, chunk_overlap=120,
            separators=["\n\n", "\n", ". ", " "]
        )
        result = splitter.split_text(text)
        return result if result else [text]


# ──────────────────────────────────────────────
# Chunking : legal contracts
# ──────────────────────────────────────────────

def chunk_legal_contract(text: str, metadata: dict) -> list[Document]:
    article_pattern = r'(?=Article\s+\d+[\.\s])'
    sections = re.split(article_pattern, text)

    if len(sections) <= 1:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=900, chunk_overlap=150,
            separators=["\n\n", "\n", ". "]
        )
        return [
            Document(page_content=c.strip(), metadata=metadata)
            for c in splitter.split_text(text) if len(c.strip()) > 20
        ]

    docs = []
    for section in sections:
        section = section.strip()
        if len(section) < 20:
            continue
        article_match = re.match(r'(Article\s+\d+[\.\s]+[^\n]{0,60})', section)
        article_title = article_match.group(1).strip() if article_match else "Article"

        if len(section) > 1200:
            sub_splitter = RecursiveCharacterTextSplitter(
                chunk_size=900, chunk_overlap=150,
                separators=["\n\n", "\n", ". "]
            )
            for j, sub in enumerate(sub_splitter.split_text(section)):
                if len(sub.strip()) > 20:
                    docs.append(Document(
                        page_content=sub.strip(),
                        metadata={**metadata, "section": article_title, "sub_chunk": j}
                    ))
        else:
            docs.append(Document(
                page_content=section,
                metadata={**metadata, "section": article_title}
            ))
    return docs


# ──────────────────────────────────────────────
# Chunking : educational content
# ──────────────────────────────────────────────

def chunk_educational(text: str, metadata: dict) -> list[Document]:
    chunks = _safe_semantic_split(text, "percentile", 88)
    return [
        Document(page_content=c.strip(), metadata=metadata)
        for c in chunks if len(c.strip()) > 20
    ]


# ──────────────────────────────────────────────
# Chunking : product sheets / prospectus
# ──────────────────────────────────────────────

def chunk_product_sheet(text: str, metadata: dict) -> list[Document]:
    section_markers = [
        r'(?=Frais[\s\n])', r'(?=Souscription)', r'(?=Rachat)',
        r'(?=Fiscalit)', r'(?=Objectif)', r'(?=Stratégie)',
        r'(?=Risque)', r'(?=Performance)', r'(?=Caractéristiques)',
        r'(?=Valeur liquidative)', r'(?=Horizon)',
    ]
    combined_pattern = '|'.join(section_markers)
    sections = re.split(combined_pattern, text)

    if len(sections) <= 1:
        chunks = _safe_semantic_split(text, "percentile", 88)
        return [
            Document(page_content=c.strip(), metadata=metadata)
            for c in chunks if len(c.strip()) > 20
        ]

    docs = []
    for section in sections:
        section = section.strip()
        if len(section) < 20:
            continue
        if len(section) <= 800:
            docs.append(Document(page_content=section, metadata=metadata))
        else:
            sub_chunks = _safe_semantic_split(section, "standard_deviation", 1.2)
            for chunk in sub_chunks:
                if len(chunk.strip()) > 20:
                    docs.append(Document(page_content=chunk.strip(), metadata=metadata))
    return docs


# ──────────────────────────────────────────────
# Chunking : regulatory texts
# ──────────────────────────────────────────────

def chunk_regulatory(text: str, metadata: dict) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700, chunk_overlap=120,
        separators=["\n\nArticle", "\n\nAlinéa", "\n\n", "\n", ". "]
    )
    return [
        Document(page_content=c.strip(), metadata=metadata)
        for c in splitter.split_text(text) if len(c.strip()) > 20
    ]


# ──────────────────────────────────────────────
# Chunking : market data / reports
# ──────────────────────────────────────────────

def chunk_market_data(text: str, metadata: dict) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=600, chunk_overlap=100,
        separators=["\n\n", "\n", ". "]
    )
    return [
        Document(page_content=c.strip(), metadata=metadata)
        for c in splitter.split_text(text) if len(c.strip()) > 20
    ]


# ──────────────────────────────────────────────
# Dispatcher
# ──────────────────────────────────────────────

def chunk_page(doc_type: str, cleaned_text: str, metadata: dict) -> list[Document]:
    dispatch = {
        "legal_contract": chunk_legal_contract,
        "educational":    chunk_educational,
        "product_sheet":  chunk_product_sheet,
        "regulatory":     chunk_regulatory,
        "market_data":    chunk_market_data,
        "general":        chunk_educational,
    }
    chunker = dispatch.get(doc_type, chunk_educational)
    return chunker(cleaned_text, metadata)