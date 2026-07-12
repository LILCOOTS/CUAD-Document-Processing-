"""
run_pipeline.py — Entrypoint for the CUAD clause extraction and summarization pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
from src.llm_client import LLMClient
from src.pipeline import run_pipeline_for_contracts

def setup_logging():
    level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(config.LOG_FILE),
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    parser = argparse.ArgumentParser(description="Run the CUAD Extraction Pipeline")
    parser.add_argument("--model", type=str, default=config.MODEL_NAME, help="Model name to use")
    parser.add_argument("--prompt-variant", type=str, default="zero_shot", help="Prompt variant (e.g. zero_shot, few_shot)")
    args = parser.parse_args()

    # Override config if passed
    config.MODEL_NAME = args.model

    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("Starting pipeline with model %s and prompt variant %s", args.model, args.prompt_variant)
    
    try:
        llm_client = LLMClient()
    except Exception as e:
        logger.error("Failed to initialize LLM client: %s", e)
        sys.exit(1)
        
    results = run_pipeline_for_contracts(
        processed_dir=config.DATA_PROCESSED_DIR,
        output_dir=config.OUTPUTS_DIR,
        llm_client=llm_client,
        prompt_variant=args.prompt_variant
    )
    
    successes = sum(1 for r in results if r["extraction_status"] == "ok")
    logger.info("Pipeline completed. %d/%d successful.", successes, len(results))

if __name__ == "__main__":
    main()
