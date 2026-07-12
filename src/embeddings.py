"""
embeddings.py — Bonus: embed clause chunks and build/persist a FAISS index.

Phase 5 implementation lives here.
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def build_index(chunks_metadata: list[dict], index_path: Path) -> None:
    """Embed *chunks_metadata* and persist a FAISS index to *index_path*.

    Phase 5 will implement the full logic.
    """
    raise NotImplementedError("Implemented in Phase 5")


def load_index(index_path: Path):
    """Load a persisted FAISS index.  Phase 5 will implement this."""
    raise NotImplementedError("Implemented in Phase 5")
