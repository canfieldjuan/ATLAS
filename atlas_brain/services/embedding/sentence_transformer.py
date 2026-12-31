"""
Sentence Transformer embedding service.

Uses sentence-transformers models (default: all-MiniLM-L6-v2, 384 dimensions) for semantic embeddings.
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    # Annotations only. atlas_brain.config imports this module for the default
    # model's name, and must stay importable where numpy is not installed.
    import numpy as np

logger = logging.getLogger("atlas.services.embedding")

# The default model's identity: its name and the hub commit it is loaded at.
# A name alone resolves to whatever the hub serves on the day of the first
# download. These are the only statements of either value; the intent router
# settings take their default from here.
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


class SentenceTransformerEmbedding:
    """
    Embedding service using sentence-transformers.

    Produces 384-dimensional vectors optimized for semantic similarity.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: Optional[str] = None,
        revision: Optional[str] = None,
        local_files_only: bool = False,
    ):
        self.model_name = model_name
        self.device = device
        # The default model always loads at its pinned revision. A revision the
        # caller gives is kept, and the pin is never applied to another model.
        if revision is None and model_name == DEFAULT_EMBEDDING_MODEL:
            revision = DEFAULT_EMBEDDING_REVISION
        self.revision = revision
        self.local_files_only = bool(local_files_only)
        self._model = None
        self._dimension = 384
        # One load at a time: holders that share this service share its load.
        self._load_lock = threading.Lock()

    @property
    def dimension(self) -> int:
        """Return embedding dimension."""
        return self._dimension

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    def load(self) -> None:
        """Load the embedding model."""
        with self._load_lock:
            self._load_locked()

    def _load_locked(self) -> None:
        if self._model is not None:
            logger.debug("Embedding model already loaded")
            return

        try:
            from sentence_transformers import SentenceTransformer

            logger.info(
                "Loading embedding model: %s (revision=%s)",
                self.model_name,
                self.revision or "unpinned",
            )
            kwargs = {
                "device": self.device,
                "local_files_only": self.local_files_only,
            }
            if self.revision is not None:
                kwargs["revision"] = self.revision
            model = SentenceTransformer(self.model_name, **kwargs)
            self._dimension = model.get_sentence_embedding_dimension()
            # Published last: is_loaded turns true only for a complete model.
            self._model = model
            logger.info(
                "Embedding model loaded (dim=%d, device=%s)",
                self._dimension,
                model.device,
            )
        except Exception as e:
            logger.error("Failed to load embedding model: %s", e)
            raise

    def unload(self) -> None:
        """Unload the model to free memory."""
        if self._model is not None:
            del self._model
            self._model = None
            logger.info("Embedding model unloaded")

    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.

        Args:
            text: Input text to embed

        Returns:
            numpy array of shape (dimension,)
        """
        if self._model is None:
            self.load()

        embedding = self._model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of input texts

        Returns:
            numpy array of shape (len(texts), dimension)
        """
        if self._model is None:
            self.load()

        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 10,
        )
        return embeddings

    def to_pgvector(self, embedding: np.ndarray) -> str:
        """
        Convert numpy embedding to pgvector format string.

        Args:
            embedding: numpy array of shape (dimension,)

        Returns:
            String in format "[0.1, 0.2, ...]" for pgvector
        """
        return "[" + ",".join(str(float(x)) for x in embedding) + "]"


# One service per identity (model name, revision, device, load policy) for the
# life of the process. Holders that ask for the same identity get the same
# object, so the model is in memory once and is loaded once. The load policy
# is part of the identity because one object has one: a holder that refuses
# the network must never share a service whose load may use it.
_services: dict[
    tuple[str, Optional[str], str, bool], SentenceTransformerEmbedding
] = {}
_services_lock = threading.Lock()


def get_embedding_service(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    *,
    device: str = "cpu",
    revision: Optional[str] = None,
    local_files_only: bool = False,
) -> SentenceTransformerEmbedding:
    """Return the process-wide embedding service for one identity.

    The device is always named. ``None`` would let the third-party package
    choose, and it chooses the GPU when one is present.

    ``local_files_only`` is the load policy: true means the load uses files
    already on disk and never the network.
    """
    if not isinstance(device, str) or not device:
        raise ValueError("embedding device must be named, for example 'cpu'")
    candidate = SentenceTransformerEmbedding(
        model_name=model_name,
        device=device,
        revision=revision,
        local_files_only=local_files_only,
    )
    identity = (
        candidate.model_name,
        candidate.revision,
        device,
        candidate.local_files_only,
    )
    with _services_lock:
        return _services.setdefault(identity, candidate)


def reset_embedding_services() -> None:
    """Forget every shared service. For test isolation; nothing is unloaded."""
    with _services_lock:
        _services.clear()
