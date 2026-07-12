"""
config.py — Central configuration for the CUAD pipeline.

All non-secret settings live here.  Secrets (API keys) belong in .env only.
Import this module wherever you need pipeline parameters; never hard-code
values in individual modules.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).parent
DATA_RAW_DIR: Path = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR: Path = ROOT_DIR / "data" / "processed"
OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
DOCS_DIR: Path = ROOT_DIR / "docs"

# Ensure critical directories exist at import time
for _d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, OUTPUTS_DIR, DOCS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Load secrets from .env (does NOT override existing env vars)
# ---------------------------------------------------------------------------
load_dotenv(ROOT_DIR / ".env")

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL: str = "http://localhost:11434/v1"
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------
MODEL_PROVIDER: str = os.getenv("MODEL_PROVIDER", "anthropic")  # "anthropic" | "openai" | "groq"
MODEL_NAME: str = "llama3.1"
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.0"))  # low for extraction consistency
MAX_TOKENS_EXTRACTION: int = 1024   # per-chunk extraction response budget
MAX_TOKENS_SUMMARY: int = 512       # summary response budget

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE_TOKENS: int = 1800
CHUNK_OVERLAP_TOKENS: int = 150

# ---------------------------------------------------------------------------
# Clause types & CUAD gold-label mapping
# ---------------------------------------------------------------------------
CLAUSE_TYPES: list[str] = [
    "termination_clause",
    "confidentiality_clause",
    "liability_clause",
]

# Maps our 3 buckets to the exact category strings used in CUAD's master CSV.
# Verified against the actual CUAD CSV (CUADv1.csv).
# Source: SCHEMA.md §1 — to be finalised once the CSV is inspected.
CUAD_CATEGORY_MAP: dict[str, list[str]] = {
    "termination_clause": [
        "Termination For Convenience",
        "Renewal Term",
        "Notice Period To Terminate Renewal",
        "Expiration Date",
    ],
    "confidentiality_clause": [
        "Non-Disparagement",
        "Non-Transferable License",
    ],
    "liability_clause": [
        "Cap On Liability",
        "Uncapped Liability",
        "Liquidated Damages",
        "Warranty Duration",
    ],
}

# ---------------------------------------------------------------------------
# Summarisation
# ---------------------------------------------------------------------------
SUMMARY_MIN_WORDS: int = 100
SUMMARY_MAX_WORDS: int = 150
SUMMARY_RETRY_LIMIT: int = 1   # one repair retry if word count violated

# ---------------------------------------------------------------------------
# Prompt variants
# ---------------------------------------------------------------------------
USE_FEW_SHOT: bool = os.getenv("USE_FEW_SHOT", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Bonus: embeddings & semantic search
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
FAISS_INDEX_PATH: Path = OUTPUTS_DIR / "faiss_index"
EMBEDDING_METADATA_PATH: Path = OUTPUTS_DIR / "embedding_metadata.json"

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
NUM_CONTRACTS: int = 50   # subset size

# ---------------------------------------------------------------------------
# Retry / rate-limit settings (for llm_client.py)
# ---------------------------------------------------------------------------
MAX_LLM_RETRIES: int = 3
RETRY_BASE_DELAY: float = 2.0   # seconds; doubles on each retry (exponential backoff)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE: Path = OUTPUTS_DIR / "pipeline.log"
