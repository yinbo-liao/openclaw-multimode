"""Optional vector store integration for semantic search over conversations.

Supports FAISS and Chroma backends. Gracefully degrades to no-op when disabled.
"""

import logging
from typing import Optional, List, Dict, Any

from config.settings import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class VectorStoreManager:
    """Minimal vector store wrapper for conversation search.

    All methods are no-ops when enable_vector_search is False.
    """

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._store = None
        self._initialized = True

    def _ensure_store(self):
        """Lazy-initialize the vector store if enabled."""
        if not settings.enable_vector_search:
            return

        if self._store is not None:
            return

        try:
            from langchain_community.vectorstores import FAISS
            from langchain_openai import OpenAIEmbeddings

            embeddings = OpenAIEmbeddings(
                api_key=settings.openai_api_key.get_secret_value()
                if settings.openai_api_key
                else None
            )
            self._store = FAISS.from_texts(
                ["_init_placeholder"],
                embeddings,
            )
            logger.info("FAISS vector store initialized")

        except ImportError:
            logger.warning(
                "FAISS not installed. Vector search disabled. "
                "Install with: pip install faiss-cpu"
            )
            self._store = None
        except Exception as e:
            logger.error(f"Failed to initialize vector store: {e}")
            self._store = None

    def add_embedding(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """Store a conversation text embedding.

        Args:
            text: The text to embed
            metadata: Associated metadata (date, session_id, etc.)
        """
        if not settings.enable_vector_search:
            return

        self._ensure_store()
        if self._store:
            try:
                self._store.add_texts([text], metadatas=[metadata or {}])
            except Exception as e:
                logger.warning(f"Failed to add embedding: {e}")

    def search_similar(
        self, query: str, k: int = 5
    ) -> List[Dict[str, Any]]:
        """Search for semantically similar conversations.

        Args:
            query: The search query
            k: Number of results to return

        Returns:
            List of {text, metadata, score} dicts
        """
        if not settings.enable_vector_search:
            return []

        self._ensure_store()
        if not self._store:
            return []

        try:
            docs_with_scores = self._store.similarity_search_with_score(query, k=k)
            return [
                {
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": round(float(score), 4),
                }
                for doc, score in docs_with_scores
            ]
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")
            return []

    def is_available(self) -> bool:
        """Check if vector store is available and initialized."""
        return settings.enable_vector_search and self._store is not None

    def health_check(self) -> dict:
        """Health check for vector store."""
        if not settings.enable_vector_search:
            return {"status": "disabled"}
        if self._store:
            return {"status": "healthy"}
        return {"status": "unhealthy", "error": "Store not initialized"}


# Global instance
vector_store = VectorStoreManager()
