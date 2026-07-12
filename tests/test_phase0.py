# Phase 0 smoke tests — verify the repo structure and config import cleanly.
# Run with: pytest tests/test_phase0.py -v

from __future__ import annotations

import importlib
from pathlib import Path


# ---------------------------------------------------------------------------
# Repository structure
# ---------------------------------------------------------------------------

EXPECTED_MODULES = [
    "config",
    "src",
    "src.data_loader",
    "src.preprocessor",
    "src.llm_client",
    "src.prompts",
    "src.clause_extractor",
    "src.summarizer",
    "src.embeddings",
    "src.semantic_search",
    "src.pipeline",
    "evaluation",
    "evaluation.evaluate",
]

EXPECTED_FILES = [
    "requirements.txt",
    ".env.example",
    "config.py",
    ".gitignore",
    "src/__init__.py",
    "evaluation/__init__.py",
    "tests/__init__.py",
]


def test_expected_files_exist() -> None:
    """All scaffold files must be present on disk."""
    root = Path(__file__).parent.parent
    for rel_path in EXPECTED_FILES:
        assert (root / rel_path).exists(), f"Missing file: {rel_path}"


def test_all_modules_importable() -> None:
    """Every src / evaluation stub must be importable without errors."""
    for module in EXPECTED_MODULES:
        importlib.import_module(module)


# ---------------------------------------------------------------------------
# config.py sanity checks
# ---------------------------------------------------------------------------

def test_config_clause_types() -> None:
    import config
    assert len(config.CLAUSE_TYPES) == 3
    assert "termination_clause" in config.CLAUSE_TYPES
    assert "confidentiality_clause" in config.CLAUSE_TYPES
    assert "liability_clause" in config.CLAUSE_TYPES


def test_config_summary_bounds() -> None:
    import config
    assert config.SUMMARY_MIN_WORDS == 100
    assert config.SUMMARY_MAX_WORDS == 150
    assert config.SUMMARY_MIN_WORDS < config.SUMMARY_MAX_WORDS


def test_config_chunk_settings() -> None:
    import config
    assert config.CHUNK_SIZE_TOKENS > 0
    assert config.CHUNK_OVERLAP_TOKENS > 0
    assert config.CHUNK_OVERLAP_TOKENS < config.CHUNK_SIZE_TOKENS


def test_config_directories_created() -> None:
    import config
    for d in (config.DATA_RAW_DIR, config.DATA_PROCESSED_DIR, config.OUTPUTS_DIR):
        assert d.exists(), f"Directory not created by config: {d}"


def test_cuad_category_map_covers_all_clause_types() -> None:
    import config
    for clause_type in config.CLAUSE_TYPES:
        assert clause_type in config.CUAD_CATEGORY_MAP, (
            f"{clause_type} missing from CUAD_CATEGORY_MAP"
        )
        assert len(config.CUAD_CATEGORY_MAP[clause_type]) > 0
