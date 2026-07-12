"""
clause_extractor.py — Extracts specific legal clauses from processed contract chunks.

Iterates over the chunks of a processed contract, prompting the LLM for specific
clause types. Aggregates the results into a contract-level extraction summary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

import config
from src.llm_client import LLMClient
from src.preprocessor import ProcessedContract, load_processed
from src.prompts import CLAUSE_EXTRACTION_SYSTEM, get_extraction_user_prompt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class ClauseResult(BaseModel):
    present: bool
    text: str = Field(description="extracted clause text, empty if not present")
    explanation: str = Field(description="one-line plain-English summary")

class ContractExtractions(BaseModel):
    contract_id: str
    termination_clause: ClauseResult
    confidentiality_clause: ClauseResult
    liability_clause: ClauseResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_id": self.contract_id,
            "termination_clause": self.termination_clause.model_dump(),
            "confidentiality_clause": self.confidentiality_clause.model_dump(),
            "liability_clause": self.liability_clause.model_dump(),
        }


# Descriptions used for prompting
CLAUSE_DESCRIPTIONS = {
    "termination_clause": "Clauses related to termination for convenience, renewal terms, notice periods to terminate, or expiration dates.",
    "confidentiality_clause": "Clauses covering confidentiality, non-disclosure obligations, and restrictions on transferring licenses.",
    "liability_clause": "Clauses establishing a cap on liability, stating uncapped liability, specifying liquidated damages, or warranty duration.",
}

# ---------------------------------------------------------------------------
# Extraction Logic
# ---------------------------------------------------------------------------

def extract_clauses_for_contract(
    contract: ProcessedContract,
    llm_client: LLMClient,
    output_dir: Path | None = None,
    prompt_variant: str = "zero_shot"
) -> ContractExtractions:
    """Iterate through chunks to find all required clauses."""
    
    found_clauses: dict[str, ClauseResult] = {}
    
    for clause_type in config.CLAUSE_TYPES:
        clause_result = _extract_single_clause(contract, clause_type, llm_client, prompt_variant)
        found_clauses[clause_type] = clause_result

    extractions = ContractExtractions(
        contract_id=contract.contract_id,
        termination_clause=found_clauses.get("termination_clause", _empty_clause()),
        confidentiality_clause=found_clauses.get("confidentiality_clause", _empty_clause()),
        liability_clause=found_clauses.get("liability_clause", _empty_clause()),
    )
    
    # Serialize if output_dir provided
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{contract.contract_id}_extractions.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(extractions.to_dict(), f, indent=2)
        logger.debug("Saved extractions to %s", out_path)
        
    return extractions


def _extract_single_clause(
    contract: ProcessedContract,
    clause_type: str,
    llm_client: LLMClient,
    prompt_variant: str
) -> ClauseResult:
    """Scan chunks until the target clause is found."""
    description = CLAUSE_DESCRIPTIONS.get(clause_type, "")
    
    # We iterate over chunks. To save tokens and time, we return early if we find it.
    for chunk in contract.chunks:
        prompt = get_extraction_user_prompt(
            chunk_text=chunk.text,
            clause_type=clause_type,
            clause_description=description,
            prompt_variant=prompt_variant
        )
        
        try:
            result: ClauseResult = llm_client.extract_structured(
                prompt=prompt,
                schema=ClauseResult,
                system=CLAUSE_EXTRACTION_SYSTEM
            )
            
            if result.present and result.text.strip():
                logger.info("[%s] Found %s in chunk %s", contract.contract_id, clause_type, chunk.chunk_id)
                return result
        except Exception as e:
            logger.warning("[%s] Extraction failed for %s on chunk %s: %s", contract.contract_id, clause_type, chunk.chunk_id, e)
            
    # Not found in any chunk
    logger.info("[%s] Clause %s not found in any chunk.", contract.contract_id, clause_type)
    return _empty_clause()


def _empty_clause() -> ClauseResult:
    return ClauseResult(present=False, text="", explanation="Not found.")


def load_extractions(json_path: Path) -> ContractExtractions:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return ContractExtractions(**data)
