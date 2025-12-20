import os
import logging
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

# ----------------- LOGGING -----------------
logger = logging.getLogger("qdrant_search")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


# ----------------- SETTINGS -----------------

@dataclass(frozen=True)
class QdrantSettings:
    url: str
    collection: str
    embedding_model: str
    batch_size: int = 16


def load_qdrant_settings() -> QdrantSettings:
    return QdrantSettings(
        url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        collection=os.getenv("QDRANT_COLLECTION", "healthcare_guidelines_new"),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        batch_size=int(os.getenv("SEARCH_EMBEDDING_BATCH_SIZE", "16")),
    )

from dotenv import load_dotenv
load_dotenv()

SETTINGS = load_qdrant_settings()


# ----------------- SEARCHER -----------------

class QdrantGuidelineSearcher:
    """
    Safe, testable Qdrant guideline searcher with batch embeddings.
    """

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        model: Optional[SentenceTransformer] = None,
        settings: QdrantSettings = SETTINGS,
    ):
        self.settings = settings

        # ---- Qdrant client ----
        self.client = client or self._create_qdrant_client()

        # ---- Embedding model ----
        self.model = model or self._load_embedding_model()

    def _create_qdrant_client(self) -> Optional[QdrantClient]:
        try:
            logger.info("Connecting to Qdrant at %s", self.settings.url)
            return QdrantClient(url=self.settings.url, prefer_grpc=False)
        except Exception as e:
            logger.exception("Failed to connect to Qdrant: %s", e)
            return None

    def _load_embedding_model(self) -> Optional[SentenceTransformer]:
        try:
            logger.info("Loading embedding model: %s", self.settings.embedding_model)
            return SentenceTransformer(self.settings.embedding_model)
        except Exception as e:
            logger.exception("Failed to load embedding model: %s", e)
            return None

    # ----------------- EMBEDDINGS -----------------

    def _encode_batch(self, texts: List[str]) -> List[List[float]]:
        """
        Encode texts in batches. Safe fallback on failure.
        """
        if not self.model:
            logger.warning("Embedding model unavailable; returning empty vectors.")
            return []

        vectors: List[List[float]] = []

        try:
            for i in range(0, len(texts), self.settings.batch_size):
                batch = texts[i : i + self.settings.batch_size]
                emb = self.model.encode(batch, convert_to_numpy=True)
                emb = emb.astype(np.float32)
                vectors.extend(vec.tolist() for vec in emb)
            return vectors
        except Exception as e:
            logger.exception("Embedding failed: %s", e)
            return []

    def _encode_query(self, query: str) -> Optional[List[float]]:
        vectors = self._encode_batch([query])
        return vectors[0] if vectors else None

    # ----------------- FILTER -----------------

    def _build_filter(self, filters: Dict[str, Any]) -> Optional[models.Filter]:
        conditions = []
        for key, value in filters.items():
            if value:
                conditions.append(
                    models.FieldCondition(
                        key=key,
                        match=models.MatchValue(value=value),
                    )
                )
        return models.Filter(must=conditions) if conditions else None

    # ----------------- SEARCH -----------------

    def search_guidelines(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        top_k: int = 5,
        score_threshold: float = 0.3,
    ) -> List[Dict[str, Any]]:

        if not query.strip():
            return []

        if not self.client:
            logger.warning("Qdrant client unavailable; returning empty result.")
            return []

        query_vector = self._encode_query(query)
        if not query_vector:
            logger.warning("Query embedding failed; returning empty result.")
            return []

        q_filter = self._build_filter(filters or {})

        try:
            results = self.client.search(
                collection_name=self.settings.collection,
                query_vector=query_vector,
                query_filter=q_filter,
                limit=top_k,
            )
        except Exception as e:
            logger.exception("Qdrant search failed: %s", e)
            return []

        output: List[Dict[str, Any]] = []
        for point in results:
            score = float(point.score)
            if score < score_threshold:
                continue

            payload = point.payload or {}
            output.append(
                {
                    "score": score,
                    "chunk_id": payload.get("chunk_id"),
                    "doc_id": payload.get("doc_id"),
                    "title": payload.get("title"),
                    "section_title": payload.get("section_title"),
                    "section_index": payload.get("section_index"),
                    "department": payload.get("department"),
                    "doc_type": payload.get("doc_type"),
                    "version": payload.get("version"),
                    "effective_date": payload.get("effective_date"),
                    "text": payload.get("text"),
                }
            )

        return sorted(output, key=lambda x: x["score"], reverse=True)
