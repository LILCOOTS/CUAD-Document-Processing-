"""
pipeline.py — Orchestrates the CUAD clause extraction and summarization flow.
"""

import csv
import json
import logging
from pathlib import Path
from typing import Any

import config
from src.clause_extractor import extract_clauses_for_contract
from src.llm_client import LLMClient
from src.preprocessor import load_processed
from src.summarizer import generate_summary

logger = logging.getLogger(__name__)


def run_pipeline_for_contracts(
    processed_dir: Path,
    output_dir: Path,
    llm_client: LLMClient,
    prompt_variant: str = "zero_shot"
) -> list[dict[str, Any]]:
    """Runs the extraction and summarization on all processed contracts."""
    results = []
    
    output_dir.mkdir(parents=True, exist_ok=True)
    extractions_dir = output_dir / "extractions"
    extractions_dir.mkdir(exist_ok=True)
    
    json_files = list(processed_dir.glob("*.json"))
    logger.info("Found %d processed contracts in %s", len(json_files), processed_dir)
    
    for idx, j_path in enumerate(json_files, 1):
        contract_id = j_path.stem
        logger.info("[%d/%d] Processing %s...", idx, len(json_files), contract_id)
        
        row = {
            "contract_id": contract_id,
            "summary": "",
            "termination_clause": "",
            "confidentiality_clause": "",
            "liability_clause": "",
            "termination_present": False,
            "confidentiality_present": False,
            "liability_present": False,
            "model_used": config.MODEL_NAME,
            "prompt_variant": prompt_variant,
            "extraction_status": "failed",
        }
        
        try:
            contract = load_processed(j_path)
            
            # Phase 2: Extraction
            extractions = extract_clauses_for_contract(contract, llm_client, output_dir=extractions_dir)
            
            row["termination_clause"] = extractions.termination_clause.text
            row["confidentiality_clause"] = extractions.confidentiality_clause.text
            row["liability_clause"] = extractions.liability_clause.text
            
            row["termination_present"] = extractions.termination_clause.present
            row["confidentiality_present"] = extractions.confidentiality_clause.present
            row["liability_present"] = extractions.liability_clause.present
            
            # Phase 3: Summarization
            summary = generate_summary(extractions, llm_client)
            row["summary"] = summary
            
            row["extraction_status"] = "ok"
            logger.info("[%s] Extraction and summarization complete.", contract_id)
            
        except Exception as e:
            logger.error("[%s] Pipeline failed for contract: %s", contract_id, e, exc_info=True)
            
        results.append(row)
        
    # Save results
    save_results(results, output_dir)
    return results


def save_results(results: list[dict[str, Any]], output_dir: Path):
    if not results:
        return
        
    # Save CSV
    csv_path = output_dir / "results.csv"
    fieldnames = list(results[0].keys())
    
    file_exists = csv_path.exists()
    mode = "a" if file_exists else "w"
    with open(csv_path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerows(results)
    logger.info("Saved final results to %s", csv_path)
        
    # Save JSON
    json_path = output_dir / "results.json"
    results_to_save = results
    if json_path.exists():
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing_data = json.load(f)
            if isinstance(existing_data, list):
                existing_data.extend(results)
                results_to_save = existing_data
        except Exception as e:
            logger.warning("Could not read existing json %s: %s", json_path, e)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_to_save, f, indent=2)
    logger.info("Saved final results to %s", json_path)
