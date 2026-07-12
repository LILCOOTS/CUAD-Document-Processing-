"""
summarizer.py — Generates executive summaries of extracted clauses.

Includes validation logic to enforce word count constraints, retrying
the LLM if the output is too short or too long.
"""

import logging
from typing import Optional

import config
from src.clause_extractor import ContractExtractions
from src.llm_client import LLMClient
from src.prompts import SUMMARIZATION_PROMPT, SUMMARIZATION_SYSTEM

logger = logging.getLogger(__name__)


def generate_summary(
    extractions: ContractExtractions,
    llm_client: LLMClient
) -> str:
    """Generate a summary of the extracted clauses, enforcing length constraints.
    
    Returns
    -------
    str
        The summary text.
    """
    # Format extractions into text block
    parts = []
    
    def _add(name: str, clause):
        if clause.present:
            parts.append(f"--- {name.replace('_', ' ').title()} ---")
            parts.append(f"Extracted Text: {clause.text}")
            parts.append(f"Explanation: {clause.explanation}\n")
    
    _add("termination_clause", extractions.termination_clause)
    _add("confidentiality_clause", extractions.confidentiality_clause)
    _add("liability_clause", extractions.liability_clause)
    
    if not parts:
        extractions_text = "No key clauses were found in this contract."
    else:
        extractions_text = "\n".join(parts)
        
    prompt = SUMMARIZATION_PROMPT.format(
        contract_id=extractions.contract_id,
        extractions_text=extractions_text,
        min_words=config.SUMMARY_MIN_WORDS,
        max_words=config.SUMMARY_MAX_WORDS,
    )
    
    summary = llm_client.complete(prompt, system=SUMMARIZATION_SYSTEM)
    
    # Validation loop
    for attempt in range(config.SUMMARY_RETRY_LIMIT):
        word_count = len(summary.split())
        
        if config.SUMMARY_MIN_WORDS <= word_count <= config.SUMMARY_MAX_WORDS:
            logger.debug("[%s] Summary length ok: %d words", extractions.contract_id, word_count)
            break
            
        logger.warning(
            "[%s] Summary length %d violates constraints [%d, %d]. Retrying (attempt %d/%d)...",
            extractions.contract_id, word_count, config.SUMMARY_MIN_WORDS, config.SUMMARY_MAX_WORDS,
            attempt + 1, config.SUMMARY_RETRY_LIMIT
        )
        
        # Append instruction to fix length
        retry_prompt = prompt + f"\n\nYour previous summary was {word_count} words long. You MUST ensure the summary is exactly between {config.SUMMARY_MIN_WORDS} and {config.SUMMARY_MAX_WORDS} words."
        summary = llm_client.complete(retry_prompt, system=SUMMARIZATION_SYSTEM)
        
    final_count = len(summary.split())
    if not (config.SUMMARY_MIN_WORDS <= final_count <= config.SUMMARY_MAX_WORDS):
        logger.warning("[%s] Summary still violated constraints after retries: %d words", extractions.contract_id, final_count)
        
    return summary
