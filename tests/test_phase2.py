"""
tests/test_phase2.py — Unit tests for Phase 2: Clause extraction.

Mocks the LLM client to verify the orchestration logic in clause_extractor.py.
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.clause_extractor import (
    ClauseResult,
    ContractExtractions,
    extract_clauses_for_contract,
    load_extractions,
)
from src.llm_client import LLMClient
from src.preprocessor import Chunk, ProcessedContract


@pytest.fixture
def dummy_contract():
    return ProcessedContract(
        contract_id="test_contract_01",
        source_pdf="dummy.pdf",
        raw_text="...",
        normalized_text="...",
        chunks=[
            Chunk(chunk_id="c0", text="chunk 0 text", start_char=0, end_char=12),
            Chunk(chunk_id="c1", text="chunk 1 text", start_char=13, end_char=25),
        ],
    )


def test_extraction_orchestration_all_found(dummy_contract, tmp_path):
    mock_client = MagicMock(spec=LLMClient)
    
    # Configure mock to always return a "found" result
    def mock_extract(prompt, schema, system):
        return ClauseResult(
            present=True,
            text="Simulated extracted text.",
            explanation="Simulated explanation."
        )
    
    mock_client.extract_structured.side_effect = mock_extract

    out_dir = tmp_path / "outputs"
    extractions = extract_clauses_for_contract(dummy_contract, mock_client, output_dir=out_dir)

    assert isinstance(extractions, ContractExtractions)
    assert extractions.contract_id == "test_contract_01"
    
    # Should be True for all
    assert extractions.termination_clause.present is True
    assert extractions.confidentiality_clause.present is True
    assert extractions.liability_clause.present is True
    
    # Saved file check
    saved_file = out_dir / "test_contract_01_extractions.json"
    assert saved_file.exists()
    
    loaded = load_extractions(saved_file)
    assert loaded.contract_id == extractions.contract_id
    assert loaded.termination_clause.text == "Simulated extracted text."


def test_extraction_orchestration_not_found(dummy_contract):
    mock_client = MagicMock(spec=LLMClient)
    
    # Configure mock to always return "not found"
    def mock_extract(prompt, schema, system):
        return ClauseResult(
            present=False,
            text="",
            explanation="Not found."
        )
    
    mock_client.extract_structured.side_effect = mock_extract

    extractions = extract_clauses_for_contract(dummy_contract, mock_client)

    # Should be False for all
    assert extractions.termination_clause.present is False
    assert extractions.confidentiality_clause.present is False
    assert extractions.liability_clause.present is False
    assert extractions.termination_clause.text == ""


def test_extraction_orchestration_partial_found(dummy_contract):
    mock_client = MagicMock(spec=LLMClient)
    
    # Configure mock to find only confidentiality
    def mock_extract(prompt, schema, system):
        if "confidentiality" in prompt.lower():
            return ClauseResult(present=True, text="Found conf", explanation="Conf")
        return ClauseResult(present=False, text="", explanation="None")
    
    mock_client.extract_structured.side_effect = mock_extract

    extractions = extract_clauses_for_contract(dummy_contract, mock_client)

    assert extractions.termination_clause.present is False
    assert extractions.confidentiality_clause.present is True
    assert extractions.liability_clause.present is False
    
    assert extractions.confidentiality_clause.text == "Found conf"
