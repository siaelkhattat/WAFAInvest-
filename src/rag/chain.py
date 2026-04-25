# src/rag/chain.py

from langchain_mistralai import ChatMistralAI
##from langchain_ollama    import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

from .retriever import WafaInvestRetriever
from .prompt    import build_prompt
from .memory    import ConversationMemory


# ──────────────────────────────────────────────
# Supported backends
# ──────────────────────────────────────────────

SUPPORTED_BACKENDS = ("mistral_api", "ollama")


def build_llm(
    backend: str     = "mistral_api",
    model: str       = None,
    temperature: float = 0.1,
    api_key: str     = None,
):
    """
    Factory — returns the right LLM based on chosen backend.

    backend="mistral_api"
        model defaults to "mistral-large-latest"
        requires MISTRAL_API_KEY in env or passed explicitly

    backend="ollama"
        model defaults to "mistral"
        requires Ollama running locally (ollama serve)
    """
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(
            f"Unknown backend '{backend}'. "
            f"Choose from: {SUPPORTED_BACKENDS}"
        )

    if backend == "mistral_api":
        import os
        resolved_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not resolved_key:
            raise EnvironmentError(
                "MISTRAL_API_KEY not found. "
                "Set it in your environment or pass api_key= explicitly."
            )
        return ChatMistralAI(
            model=model or "mistral-large-latest",
            temperature=temperature,
            mistral_api_key=resolved_key,
        )

    # if backend == "ollama":
    #     return ChatOllama(
    #         model=model or "mistral",
    #         temperature=temperature,
    #         num_ctx=8192,
    #     )


class WafaInvestRAGChain:
    """
    Full RAG chain for WafaInvest Intelligence.

    Supports two backends transparently :
        backend="mistral_api" → Mistral cloud API
        backend="ollama"      → local Mistral via Ollama

    Flow per question :
        question
          → retriever (vector search + reranking)
          → formatted document context
          → prompt (system + history + question)
          → LLM (Mistral API or Ollama)
          → text answer
          → saved to memory
    """

    def __init__(
        self,
        retriever : WafaInvestRetriever = None,
        llm                             = None,
        memory    : ConversationMemory  = None,
        backend   : str                 = "mistral_api",
        model     : str                 = None,
        temperature: float              = 0.1,
        api_key   : str                 = None,
    ):
        self.retriever = retriever or WafaInvestRetriever()
        self.llm       = llm or build_llm(
            backend=backend,
            model=model,
            temperature=temperature,
            api_key=api_key,
        )
        self.memory  = memory or ConversationMemory()
        self.prompt  = build_prompt()
        self.parser  = StrOutputParser()
        self._chain  = self.prompt | self.llm | self.parser

    def ask(
        self,
        question     : str,
        filter_source   : str = None,
        filter_doc_type : str = None,
        verbose      : bool   = False,
    ) -> dict:
        """
        Ask a question and get a sourced answer.

        Returns:
            {
                "answer":  str,
                "sources": list[Document],
                "context": str,
                "turn":    int,
            }
        """
        # ── 1. Retrieval ──
        docs    = self.retriever.retrieve(
            query=question,
            filter_source=filter_source,
            filter_doc_type=filter_doc_type,
        )
        context = self.retriever.format_context(docs)

        if verbose:
            print(f"\n[RETRIEVAL] {len(docs)} documents retrieved")
            for d in docs:
                print(
                    f"  score={d.metadata.get('rerank_score','?')} "
                    f"| {d.metadata.get('title','?')[:50]}"
                )

        # ── 2. Generation ──
        answer = self._chain.invoke({
            "context":      context,
            "chat_history": self.memory.get_history(),
            "question":     question,
        })

        # ── 3. Save to memory ──
        self.memory.add_turn(question, answer)

        return {
            "answer":  answer,
            "sources": docs,
            "context": context,
            "turn":    self.memory.turn_count(),
        }

    def reset(self) -> None:
        self.memory.clear()
        print("Session reset.")