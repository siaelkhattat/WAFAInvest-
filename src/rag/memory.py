# src/rag/memory.py

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


class ConversationMemory:
    """
    Gestion de l'historique de conversation multi-turn.

    Stocke les échanges (question, réponse) et les expose
    au format attendu par ChatPromptTemplate (liste de BaseMessage).

    Le trimming automatique évite de dépasser la fenêtre
    de contexte de Mistral (32k tokens — on vise 10 tours max).
    """

    def __init__(self, max_turns: int = 10):
        self.max_turns = max_turns
        self._history: list[BaseMessage] = []

    def add_turn(self, question: str, answer: str) -> None:
        """Ajoute un échange question/réponse à l'historique."""
        self._history.append(HumanMessage(content=question))
        self._history.append(AIMessage(content=answer))
        self._trim()

    def get_history(self) -> list[BaseMessage]:
        """Retourne l'historique au format LangChain."""
        return self._history.copy()

    def _trim(self) -> None:
        """
        Conserve uniquement les max_turns derniers échanges.
        Chaque tour = 1 HumanMessage + 1 AIMessage = 2 messages.
        """
        max_messages = self.max_turns * 2
        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

    def clear(self) -> None:
        """Réinitialise l'historique (nouvelle session)."""
        self._history = []

    def is_empty(self) -> bool:
        return len(self._history) == 0

    def turn_count(self) -> int:
        return len(self._history) // 2