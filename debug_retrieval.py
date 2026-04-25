# debug_retrieval.py  (racine du projet)

import os
from dotenv import load_dotenv
load_dotenv()

from src.embeddings.embedder import load_embedding_model
from src.embeddings.store    import get_vectorstore
from src.embeddings.reranker import load_reranker
from src.rag.retriever       import WafaInvestRetriever

embedding_model = load_embedding_model()
vectorstore     = get_vectorstore(embedding_model)
reranker        = load_reranker()

retriever = WafaInvestRetriever(
    vectorstore=vectorstore,
    reranker=reranker,
    k_retrieve=20,
    k_final=5,
)

test_questions = [
    "Quels sont les frais de souscription pour Attijari Gold ?",
    "Quel est le coût du service Cash Express Automatic ?",
    "Quels documents pour exercer le droit de rectification des données personnelles ?",
    "Quelles sont les cinq catégories d'OPCVM ?",
    "Quel est l'objectif de gestion du fonds Attijari Gold ?",
]

for question in test_questions:
    print(f"\n{'='*60}")
    print(f"QUESTION : {question}")
    print(f"{'='*60}")

    docs = retriever.retrieve(query=question)

    if not docs:
        print("  ⚠️  RETRIEVER RETOURNE 0 DOCUMENTS")
    else:
        for i, doc in enumerate(docs, 1):
            print(f"\n  [{i}] score={doc.metadata.get('rerank_score','?')}")
            print(f"       title={doc.metadata.get('title','?')}")
            print(f"       source={doc.metadata.get('source','?')}")
            print(f"       doc_type={doc.metadata.get('doc_type','?')}")
            print(f"       contenu={doc.page_content[:150]}...")