"""Qdrant vector storage and semantic search."""

import logging
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from .config import config
from .late_chunking import LateChunkingProcessor


class QdrantVectorDB:
    """Store embedded document chunks in local or remote Qdrant."""

    def __init__(self) -> None:
        self.logger = logging.getLogger(__name__)
        self.config = config
        self._setup_embedding_model()
        self._setup_qdrant_client()

    def _setup_embedding_model(self) -> None:
        """Load the configured embedding model and optional late chunker."""
        model_name = self.config.chunking.embedding_model
        cache_folder = Path(self.config.docling.artifacts_path).resolve() / "embeddings"
        cache_folder.mkdir(parents=True, exist_ok=True)

        self.logger.info("Loading embedding model: %s", model_name)
        model_kwargs: dict[str, Any] = {}
        if "jina-embeddings-v4" in model_name.lower():
            model_kwargs["default_task"] = "retrieval"

        self.embedding_model = SentenceTransformer(
            model_name,
            cache_folder=str(cache_folder),
            model_kwargs=model_kwargs,
            trust_remote_code="jina-embeddings-v4" in model_name.lower(),
        )
        dimension = self.embedding_model.get_embedding_dimension()
        if dimension is None:
            raise RuntimeError(
                f"Could not determine embedding dimension for {model_name}"
            )
        if dimension != self.config.database.embedding_dimension:
            raise RuntimeError(
                f"Embedding model {model_name} produces {dimension} dimensions, "
                f"but Qdrant is configured for "
                f"{self.config.database.embedding_dimension}. "
                "Update the configuration or use a model-specific collection."
            )
        self.late_chunking = (
            LateChunkingProcessor(model_name=model_name)
            if self.config.chunking.supports_late_chunking(model_name)
            else None
        )
        self.logger.info("Embedding model loaded with dimension %d", dimension)

    def _setup_qdrant_client(self) -> None:
        """Connect to embedded persistent or remote Qdrant."""
        if self.config.database.deployment_mode == "local":
            Path(self.config.database.local_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=self.config.database.local_path)
            self.logger.info(
                "Using embedded Qdrant at %s", self.config.database.local_path
            )
        else:
            self.client = QdrantClient(
                url=self.config.database.qdrant_url,
                api_key=self.config.database.qdrant_api_key or None,
            )
            self.logger.info(
                "Connected to remote Qdrant at %s", self.config.database.qdrant_url
            )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """Create the collection with the configured embedding dimension."""
        collection_name = self.config.database.collection_name
        if self.client.collection_exists(collection_name):
            vectors = self.client.get_collection(collection_name).config.params.vectors
            if not isinstance(vectors, VectorParams):
                raise RuntimeError(
                    f"Collection {collection_name} uses named vectors; "
                    "this application expects one unnamed vector"
                )
            if vectors.size != self.config.database.embedding_dimension:
                raise RuntimeError(
                    f"Collection {collection_name} has {vectors.size} dimensions, "
                    f"but the configured model expects "
                    f"{self.config.database.embedding_dimension}. "
                    "Reprocess into a new collection."
                )
            return

        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=self.config.database.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )
        self.logger.info("Created Qdrant collection %s", collection_name)

    def generate_embedding(self, text: str) -> list[float]:
        """Convert text to an embedding vector."""
        embedding = self.embedding_model.encode(text, convert_to_tensor=False)
        return embedding.tolist()

    def insert_document(
        self,
        doc_id: str,
        text_chunks: list[str],
        metadata: dict[str, Any] | None = None,
        chunk_metadata: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Replace a document's chunks in Qdrant."""
        vectors = [chunk for chunk in text_chunks if chunk.strip()]
        if not vectors:
            self.logger.warning("No valid chunks to insert for document %s", doc_id)
            return False

        points = []
        for index, chunk in enumerate(vectors):
            payload: dict[str, Any] = {
                "text": chunk,
                "document_id": doc_id,
                "chunk_index": index,
                "embedding_model": self.config.chunking.embedding_model,
            }
            if metadata:
                payload.update(
                    {
                        "file_path": metadata.get("file_path", ""),
                        "file_size": metadata.get("file_size", 0),
                        "processed_at": metadata.get("processed_at", ""),
                        "processing_time": metadata.get("processing_time", 0.0),
                    }
                )
            if chunk_metadata and index < len(chunk_metadata):
                images = chunk_metadata[index].get("images", [])
                payload["has_images"] = bool(images)
                payload["image_hashes"] = [image["hash"] for image in images[:5]]
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=self.generate_embedding(chunk),
                    payload=payload,
                )
            )

        self.delete_document(doc_id)
        self.client.upsert(
            collection_name=self.config.database.collection_name,
            points=points,
            wait=True,
        )
        self.logger.info("Inserted %d chunks for document %s", len(points), doc_id)
        return True

    def insert_document_with_late_chunking(
        self,
        doc_id: str,
        full_document: str,
        metadata: dict[str, Any] | None = None,
        max_chunk_length: int = 800,
    ) -> bool:
        """Replace a document using token-level late chunk embeddings."""
        if self.late_chunking is None:
            raise RuntimeError(
                f"Late chunking is not supported for "
                f"{self.config.chunking.embedding_model}"
            )

        chunks, chunk_embeddings = self.late_chunking.process_document(
            full_document, max_chunk_length
        )
        if not chunks:
            self.logger.warning("Late chunking produced no chunks for %s", doc_id)
            return False

        points = []
        for index, (chunk, embedding) in enumerate(
            zip(chunks, chunk_embeddings, strict=True)
        ):
            if not chunk.strip():
                continue
            payload: dict[str, Any] = {
                "text": chunk,
                "document_id": doc_id,
                "chunk_index": index,
                "chunking_method": "late_chunking",
                "embedding_model": self.config.chunking.embedding_model,
            }
            if metadata:
                payload.update(
                    {
                        "file_path": metadata.get("file_path", ""),
                        "file_size": metadata.get("file_size", 0),
                        "processed_at": metadata.get("processed_at", ""),
                        "processing_time": metadata.get("processing_time", 0.0),
                        "has_images": metadata.get("has_images", False),
                        "image_hashes": list(metadata.get("image_hashes", [])[:5]),
                    }
                )
            vector = (
                embedding.tolist() if hasattr(embedding, "tolist") else list(embedding)
            )
            points.append(
                PointStruct(id=str(uuid.uuid4()), vector=vector, payload=payload)
            )

        self.delete_document(doc_id)
        self.client.upsert(
            collection_name=self.config.database.collection_name,
            points=points,
            wait=True,
        )
        self.logger.info(
            "Inserted %d late-chunking vectors for document %s", len(points), doc_id
        )
        return True

    def search_similar(
        self, query: str, limit: int = 5, document_filter: str | None = None
    ) -> list[dict[str, Any]]:
        """Find similar text chunks using cosine similarity."""
        query_filter = None
        if document_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_filter),
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.config.database.collection_name,
            query=self.generate_embedding(query),
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "text": result.payload.get("text", ""),
                "document_id": result.payload.get("document_id", ""),
                "chunk_index": result.payload.get("chunk_index", 0),
                "file_path": result.payload.get("file_path", ""),
                "similarity_score": result.score,
                "has_images": result.payload.get("has_images", False),
                "image_hashes": result.payload.get("image_hashes", []),
            }
            for result in response.points
            if result.payload is not None
        ]

    def get_collection_stats(self) -> dict[str, Any]:
        """Return collection existence, count, and location."""
        collection_name = self.config.database.collection_name
        exists = self.client.collection_exists(collection_name)
        if not exists:
            return {"exists": False}
        count = self.client.count(
            collection_name=collection_name,
            exact=True,
        ).count
        return {
            "exists": True,
            "name": collection_name,
            "database_path": self.config.database.get_connection_uri(),
            "vectors_count": count,
            "total_entities": count,
        }

    def delete_document(self, doc_id: str) -> bool:
        """Remove all chunks belonging to a document."""
        self.client.delete(
            collection_name=self.config.database.collection_name,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
        return True

    def close(self) -> None:
        """Close the Qdrant client."""
        if hasattr(self, "client"):
            self.client.close()
