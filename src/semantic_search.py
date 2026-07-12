"""
semantic_search.py — Bonus: query interface over the FAISS clause index.
"""

import json
import logging
from pathlib import Path
from typing import List, Dict, Any, TypedDict

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger(__name__)

# Constants
MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_FILE = config.OUTPUTS_DIR / "faiss_index"
METADATA_FILE = config.OUTPUTS_DIR / "embedding_metadata.json"


class SearchResult(TypedDict):
    """One ranked search result."""
    chunk_id: str
    contract_id: str
    clause_type: str
    text: str
    embedding_model: str
    score: float


def _build_index() -> None:
    """
    Builds a FAISS index from all chunks in the processed data directory.
    Serializes the index and metadata to disk.
    """
    logger.info("Initializing SentenceTransformer: %s", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)
    
    metadata = []
    texts = []
    
    json_files = list(config.DATA_PROCESSED_DIR.glob("*.json"))
    logger.info("Found %d processed files to index", len(json_files))
    
    for fpath in json_files:
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                contract = json.load(f)
                
            contract_id = contract.get("contract_id", fpath.stem)
            
            for chunk in contract.get("chunks", []):
                chunk_id = chunk["chunk_id"]
                text = chunk["text"]
                
                texts.append(text)
                metadata.append({
                    "contract_id": contract_id,
                    "chunk_id": chunk_id,
                    "clause_type": "", # default empty for chunks
                    "text": text,
                    "embedding_model": MODEL_NAME
                })
        except Exception as e:
            logger.error("Failed to read %s: %s", fpath, e)
            
    if not texts:
        logger.warning("No texts found to index.")
        return
        
    logger.info("Embedding %d chunks...", len(texts))
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")
    
    logger.info("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    logger.info("Saving index to %s", INDEX_FILE)
    faiss.write_index(index, str(INDEX_FILE))
    
    logger.info("Saving metadata to %s", METADATA_FILE)
    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        
    logger.info("Indexing complete.")


def search_clauses(query: str, top_k: int = 5) -> List[SearchResult]:
    """
    Loads the FAISS index and searches for the closest matches to the query.
    
    Args:
        query: The semantic search query.
        top_k: Number of results to return.
        
    Returns:
        A list of SearchResult dicts.
    """
    if not INDEX_FILE.exists() or not METADATA_FILE.exists():
        logger.info("Index or metadata not found. Building index...")
        _build_index()
        
    logger.info("Loading FAISS index and metadata...")
    index = faiss.read_index(str(INDEX_FILE))
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    model = SentenceTransformer(MODEL_NAME)
    
    logger.info("Embedding query: %s", query)
    query_emb = model.encode([query]).astype("float32")
    
    distances, indices = index.search(query_emb, top_k)
    
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx < len(metadata):
            match = metadata[idx].copy()
            match["score"] = float(dist)
            results.append(match)
            
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # _build_index() can be called manually if you just want to build it.
    
    # Test search
    print("\nTest Search:")
    res = search_clauses("agreement termination conditions", top_k=2)
    for r in res:
        print(f"Contract: {r['contract_id']}, Chunk: {r['chunk_id']}, Dist: {r['score']:.4f}")
        print(f"Text snippet: {r['text'][:100]}...\n")
