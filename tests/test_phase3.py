"""
tests/test_phase3.py — Unit tests for Phase 3: Summarization.

Mocks the LLM client to verify the retry logic for length constraints.
"""

from unittest.mock import MagicMock

import pytest

import config
from src.clause_extractor import ClauseResult, ContractExtractions
from src.llm_client import LLMClient
from src.summarizer import generate_summary


@pytest.fixture
def dummy_extractions():
    return ContractExtractions(
        contract_id="test_contract_01",
        termination_clause=ClauseResult(present=True, text="Term text", explanation="Term exp"),
        confidentiality_clause=ClauseResult(present=False, text="", explanation="No conf"),
        liability_clause=ClauseResult(present=True, text="Liab text", explanation="Liab exp"),
    )


def test_summarization_length_ok(dummy_extractions, monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_MIN_WORDS", 10)
    monkeypatch.setattr(config, "SUMMARY_MAX_WORDS", 20)
    
    mock_client = MagicMock(spec=LLMClient)
    # 15 words
    mock_client.complete.return_value = "This is a perfect summary that contains exactly fifteen words and meets all our requirements."
    
    summary = generate_summary(dummy_extractions, mock_client)
    
    assert summary == "This is a perfect summary that contains exactly fifteen words and meets all our requirements."
    assert mock_client.complete.call_count == 1


def test_summarization_retry_logic(dummy_extractions, monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_MIN_WORDS", 10)
    monkeypatch.setattr(config, "SUMMARY_MAX_WORDS", 20)
    monkeypatch.setattr(config, "SUMMARY_RETRY_LIMIT", 1)
    
    mock_client = MagicMock(spec=LLMClient)
    
    # First attempt: 5 words (too short). Second attempt: 15 words (ok).
    mock_client.complete.side_effect = [
        "Too short of a summary.", 
        "This is a perfect summary that contains exactly fifteen words and meets all our requirements."
    ]
    
    summary = generate_summary(dummy_extractions, mock_client)
    
    assert summary == "This is a perfect summary that contains exactly fifteen words and meets all our requirements."
    assert mock_client.complete.call_count == 2


def test_summarization_exhausts_retries(dummy_extractions, monkeypatch):
    monkeypatch.setattr(config, "SUMMARY_MIN_WORDS", 10)
    monkeypatch.setattr(config, "SUMMARY_MAX_WORDS", 20)
    monkeypatch.setattr(config, "SUMMARY_RETRY_LIMIT", 1)
    
    mock_client = MagicMock(spec=LLMClient)
    
    # Always returns too short
    mock_client.complete.return_value = "Too short."
    
    summary = generate_summary(dummy_extractions, mock_client)
    
    assert summary == "Too short."
    assert mock_client.complete.call_count == 2
