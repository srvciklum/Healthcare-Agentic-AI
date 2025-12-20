import os
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Iterable

import numpy as np
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models

# Optional: load .env if you use it
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ----------------- LOGGING -----------------
logger = logging.getLogger("qdrant_ingest")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO").upper())


# ----------------- SETTINGS -----------------

@dataclass(frozen=True)
class IngestSettings:
    qdrant_url: str
    qdrant_collection: str
    embedding_model_name: str
    embedding_dim: int
    chunks_metadata_file: Path

    # batching knobs
    embedding_batch_size: int = 32
    upsert_batch_size: int = 256

    # collection reset behavior
    recreate_collection: bool = True         # drop + recreate schema (destructive)
    clear_collection: bool = False           # delete all points, keep schema


def load_settings() -> IngestSettings:
    base_dir = Path(__file__).resolve().parent

    chunks_path = os.getenv("CHUNKS_METADATA_FILE", "").strip()
    if chunks_path:
        chunks_file = Path(chunks_path)
    else:
        chunks_file = base_dir / "chunks" / "chunks_metadata.json"

    return IngestSettings(
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "healthcare_guidelines_new").strip(),
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME",
            "sentence-transformers/all-MiniLM-L6-v2",
        ).strip(),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
        chunks_metadata_file=chunks_file,
        embedding_batch_size=int(os.getenv("EMBEDDING_BATCH_SIZE", "32")),
        upsert_batch_size=int(os.getenv("UPSERT_BATCH_SIZE", "256")),
        recreate_collection=os.getenv("RECREATE_COLLECTION", "true").lower() in {"1", "true", "yes", "y"},
        clear_collection=os.getenv("CLEAR_COLLECTION", "false").lower() in {"1", "true", "yes", "y"},
    )


SETTINGS = load_settings()


# ----------------- HELPERS -----------------

def _chunks(lst: List[Any], n: int) -> Iterable[List[Any]]:
    for i in range(0, len(lst), n):
        yield lst[i:i + n]


def load_chunks(settings: IngestSettings) -> List[Dict[str, Any]]:
    """
    Safe file loader with clear error logs.
    """
    path = settings.chunks_metadata_file
    try:
        if not path.exists():
            raise FileNotFoundError(f"chunks_metadata.json not found at: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError("chunks_metadata.json must contain a JSON array (list of chunks).")
        return data
    except Exception as e:
        logger.exception("Failed to load chunks metadata file: %s", e)
        return []


def init_qdrant_client(settings: IngestSettings) -> Optional[QdrantClient]:
    try:
        logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
        return QdrantClient(url=settings.qdrant_url, prefer_grpc=False)
    except Exception as e:
        logger.exception("Failed to initialize Qdrant client: %s", e)
        return None


def maybe_recreate_collection(client: QdrantClient, settings: IngestSettings) -> bool:
    """
    Recreate collection (destructive). Returns True if OK, else False.
    """
    try:
        logger.warning("Recreating collection (destructive): %s", settings.qdrant_collection)
        client.recreate_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(
                size=settings.embedding_dim,
                distance=models.Distance.COSINE,
            ),
        )
        return True
    except Exception as e:
        logger.exception("Failed to recreate Qdrant collection: %s", e)
        return False


def clear_collection_points(client: QdrantClient, collection_name: str) -> bool:
    """
    Deletes ALL points from an existing collection without dropping schema.
    Returns True if successful, else False.

    Strategy:
      1) Try match-all filter delete (fastest)
      2) Fallback: scroll IDs and delete in batches
    """
    # --- Strategy 1: Match-all delete (preferred) ---
    try:
        logger.warning("Clearing ALL points from collection (match-all delete): %s", collection_name)

        # Match-all filter: empty must list
        match_all_filter = models.Filter(must=[])

        client.delete(
            collection_name=collection_name,
            points_selector=models.FilterSelector(filter=match_all_filter),
            wait=True,
        )
        logger.info("Collection cleared using match-all filter delete.")
        return True

    except Exception as e:
        logger.warning("Match-all delete failed; trying scroll+delete fallback. Error: %s", e)

    # --- Strategy 2: Scroll IDs and delete in batches ---
    try:
        logger.warning("Clearing collection using scroll+delete fallback: %s", collection_name)

        next_page_offset = None
        deleted_total = 0

        while True:
            points, next_page_offset = client.scroll(
                collection_name=collection_name,
                limit=512,
                offset=next_page_offset,
                with_payload=False,
                with_vectors=False,
            )

            if not points:
                break

            batch_ids = [p.id for p in points if p.id is not None]
            if batch_ids:
                client.delete(
                    collection_name=collection_name,
                    points_selector=models.PointIdsList(points=batch_ids),
                    wait=True,
                )
                deleted_total += len(batch_ids)

            if next_page_offset is None:
                break

        logger.info("Cleared collection via scroll+delete. Deleted points=%d", deleted_total)
        return True

    except Exception as e:
        logger.exception("Failed to clear collection via scroll+delete: %s", e)
        return False


def load_embedding_model(settings: IngestSettings) -> Optional[SentenceTransformer]:
    try:
        logger.info("Loading embedding model: %s", settings.embedding_model_name)
        return SentenceTransformer(settings.embedding_model_name)
    except Exception as e:
        logger.exception("Failed to load embedding model: %s", e)
        return None


def embed_texts_in_batches(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int,
) -> List[List[float]]:
    """
    Batch embedding. Returns vectors aligned with texts.
    """
    vectors: List[List[float]] = []
    try:
        for batch in _chunks(texts, batch_size):
            emb = model.encode(batch, convert_to_numpy=True)
            emb = emb.astype(np.float32)
            vectors.extend(vec.tolist() for vec in emb)
        return vectors
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        return []


def upsert_points_in_batches(
    client: QdrantClient,
    collection_name: str,
    points: List[models.PointStruct],
    batch_size: int,
) -> bool:
    """
    Batch upsert points. Returns True if all batches succeed.
    """
    try:
        for batch in _chunks(points, batch_size):
            client.upsert(collection_name=collection_name, points=batch)
        return True
    except Exception as e:
        logger.exception("Qdrant upsert failed: %s", e)
        return False


# ----------------- MAIN INGEST -----------------

def ingest_chunks(settings: IngestSettings = SETTINGS) -> int:
    """
    Returns count of ingested points.
    """
    chunks = load_chunks(settings)
    if not chunks:
        logger.error("No chunks loaded; aborting ingestion.")
        return 0

    logger.info("Loaded %d chunks from metadata.", len(chunks))

    model = load_embedding_model(settings)
    if model is None:
        logger.error("Embedding model unavailable; aborting ingestion.")
        return 0

    client = init_qdrant_client(settings)
    if client is None:
        logger.error("Qdrant client unavailable; aborting ingestion.")
        return 0

    # Collection reset behavior:
    # - RECREATE_COLLECTION=true  -> drop + recreate schema (destructive)
    # - else if CLEAR_COLLECTION=true -> delete all points, keep schema
    # - else -> append/upsert into existing collection
    if settings.recreate_collection:
        if not maybe_recreate_collection(client, settings):
            logger.error("Collection recreate failed; aborting ingestion.")
            return 0
    elif settings.clear_collection:
        ok = clear_collection_points(client, settings.qdrant_collection)
        if not ok:
            logger.error("Failed to clear collection; aborting ingestion.")
            return 0
    else:
        logger.info("No recreate/clear selected; will upsert into existing collection.")

    # Prepare payloads + texts
    texts: List[str] = []
    payloads: List[Dict[str, Any]] = []
    ids: List[int] = []

    for i, chunk in enumerate(chunks):
        try:
            text = chunk["text"]
            point_id = i  # keep your original behavior

            payload = {
                "chunk_id": chunk.get("chunk_id"),
                "doc_id": chunk.get("doc_id"),
                "chunk_file": chunk.get("chunk_file"),
                "title": chunk.get("title"),
                "section_title": chunk.get("section_title"),
                "section_index": chunk.get("section_index"),
                "department": chunk.get("department", ""),
                "doc_type": chunk.get("doc_type", ""),
                "version": chunk.get("version", ""),
                "effective_date": chunk.get("effective_date", ""),
                "text": text,
            }

            texts.append(text)
            payloads.append(payload)
            ids.append(point_id)

        except KeyError as e:
            logger.warning("Skipping chunk %d due to missing required key: %s", i, e)
        except Exception as e:
            logger.warning("Skipping chunk %d due to unexpected error: %s", i, e)

    if not texts:
        logger.error("No valid chunks after validation; aborting ingestion.")
        return 0

    # Batch embeddings
    vectors = embed_texts_in_batches(model, texts, batch_size=settings.embedding_batch_size)
    if not vectors or len(vectors) != len(texts):
        logger.error("Embedding failed or returned mismatched vector count; aborting.")
        return 0

    # Build points
    points: List[models.PointStruct] = []
    for pid, vec, payload in zip(ids, vectors, payloads):
        points.append(models.PointStruct(id=pid, vector=vec, payload=payload))

    logger.info("Uploading %d points to Qdrant (upsert_batch=%d)...", len(points), settings.upsert_batch_size)

    ok = upsert_points_in_batches(
        client=client,
        collection_name=settings.qdrant_collection,
        points=points,
        batch_size=settings.upsert_batch_size,
    )
    if not ok:
        logger.error("Ingestion failed during upsert.")
        return 0

    logger.info("Ingestion complete.")
    return len(points)


def main():
    count = ingest_chunks()
    print(f"Ingested points: {count}")


if __name__ == "__main__":
    main()
