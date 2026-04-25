# src/embeddings/embedder.py

from langchain_huggingface import HuggingFaceEmbeddings


class E5EmbeddingModel:
    """
    Wrapper around multilingual-e5-large that handles
    the mandatory prefixes manually since langchain-huggingface
    no longer accepts query_instruction / embed_instruction params.

    multilingual-e5-large requires :
        "passage: " prefix  → for chunks at indexing time
        "query: "   prefix  → for questions at search time

    This wrapper exposes the same interface as HuggingFaceEmbeddings
    so it plugs directly into ChromaDB and LangChain retrievers.
    """

    def __init__(self):
        self._model = HuggingFaceEmbeddings(
            model_name="intfloat/multilingual-e5-large",
            model_kwargs={"device": "cpu"},
            encode_kwargs={
                "normalize_embeddings": True,
                "batch_size": 32,
            },
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Called at indexing time — injects 'passage: ' prefix."""
        prefixed = [f"passage: {t}" for t in texts]
        return self._model.embed_documents(prefixed)

    def embed_query(self, text: str) -> list[float]:
        """Called at search time — injects 'query: ' prefix."""
        return self._model.embed_query(f"query: {text}")


def load_embedding_model() -> E5EmbeddingModel:
    """Returns the E5 embedding model ready for ChromaDB."""
    return E5EmbeddingModel()