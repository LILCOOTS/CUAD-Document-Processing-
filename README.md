# CUAD Contract Clause Extraction & Summarization Pipeline


## Overview
This repository contains a robust data pipeline that extracts and summarizes specific legal clauses from the CUAD (Contract Understanding Atticus Dataset) using Large Language Models (LLMs). The system is designed to identify and extract three core types of clauses:


1. **Termination Clauses**  (e.g., Termination for Convenience, Renewal Terms)
2. **Confidentiality Clauses** (e.g., Non-Disparagement, Non-Transferable License)
3. **Liability Clauses** (e.g., Cap on Liability, Uncapped Liability)


It employs a chunk-based retrieval and extraction approach (to bypass context window limits), validates the LLM outputs using Pydantic, and summarizes the extracted information while strictly adhering to word count constraints.

## High-Level Architecture

The pipeline consists of the following key phases:

1. **Data Loader & Preprocessor:** Parses PDF contracts (using `pdfplumber` and `PyMuPDF`), cleans the text, and chunks it into overlapping segments (token-based and heading-based chunking).
2. **Clause Extractor:** Iterates over the chunks and calls the LLM (with JSON schema validation) to extract clause text and indicate presence. It uses an early-stopping mechanism once a clause is found to save API calls.
3. **Summarizer:** Aggregates the extracted clauses for a given contract and uses the LLM to generate a concise plain-English summary (100–150 words), with a retry loop to enforce length constraints.
4. **Pipeline Orchestrator:** Ties the modules together, manages concurrency, handles errors gracefully, and outputs the final structured results.
5. **Bonus Features:**
   - **Semantic Search:** Embeds contract chunks using SentenceTransformers (`all-MiniLM-L6-v2`) and creates a FAISS index for high-speed semantic retrieval.
   - **Few-Shot Prompting:** Compares zero-shot LLM performance against few-shot prompting via an automated evaluation script.

### Sequence Diagram

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant DP as Data Preprocessor
    participant CE as Clause Extractor
    participant LLM as LLM API
    participant S as Summarizer
    
    P->>DP: Process PDF (contract)
    DP-->>P: Return normalized text & chunks
    
    P->>CE: Extract clauses from chunks
    loop For each chunk
        CE->>LLM: Prompt with chunk text + schema
        LLM-->>CE: Structured JSON Output
        alt Clause Found
            CE->>CE: Early stop for this clause type
        end
    end
    CE-->>P: Extracted Clauses & Metadata
    
    P->>S: Summarize extracted clauses
    S->>LLM: Prompt with extraction data + word limit
    LLM-->>S: Summary Text
    alt Word count violated
        S->>LLM: Retry with length constraints
    end
    S-->>P: Final Summary
    
    P->>P: Append to results.csv & results.json
```

## Quickstart Guide

### Prerequisites
- Python 3.10+
- Install dependencies: `pip install -r requirements.txt`
- Set your LLM API keys in a `.env` file at the root of the project:
  ```env
  ANTHROPIC_API_KEY=your_api_key_here
  OPENAI_API_KEY=your_optional_openai_key
  ```

### Configuration
Adjust pipeline settings in `config.py` (e.g., `MAX_LLM_RETRIES`, `CHUNK_SIZE_TOKENS`, `MODEL_NAME`, `USE_FEW_SHOT`).

### Execution
Run the full pipeline over the dataset:
```bash
python -m scripts.run_pipeline
```
To run the few-shot variant for comparison:
```bash
python -m scripts.run_pipeline --prompt-variant few_shot
```

### Outputs
- **`outputs/results.csv`**: Tabular format of all extractions, presence booleans, and summaries.
- **`outputs/results.json`**: Machine-readable JSON output of the exact same data.
- **`data/processed/`**: Cached intermediate chunked JSON files for each contract.

## Evaluation
To evaluate the pipeline against the CUAD gold-standard labels, run the evaluation script:
```bash
python -m evaluation.evaluate
```
This generates an `evaluation/report.md` detailing Precision, Recall, F1 scores, and ROUGE-L metrics for both `zero_shot` and `few_shot` variants.

### Evaluation Results (Llama 3.1 - Zero-shot)

Our pipeline was evaluated against the `CUADv1.csv` gold standard over the subset of 50 contracts. Because our pipeline is prompted to produce *plain-English executive summaries* of clauses rather than verbatim textual spans, our metrics emphasize the accurate detection of clause presence (Precision and Recall) over exact string overlap (ROUGE).

| Clause Type | Precision | Recall | F1 Score |
|-------------|-----------|--------|----------|
| **Termination Clause** | 1.000 | 0.680 | 0.810 |
| **Confidentiality Clause**| 1.000 | 0.740 | 0.851 |
| **Liability Clause** | 1.000 | 0.560 | 0.718 |

*(Note: The model achieved a perfect Precision of 1.000 across all clauses, meaning zero false positives!)*

## Bonus Features Implemented

As requested in the assignment parameters, the following bonus features have been fully implemented:

1. **Semantic Search using Embeddings**: 
   The pipeline generates embeddings for every text chunk using `sentence-transformers/all-MiniLM-L6-v2` and indexes them into a FAISS vector database. You can perform natural language semantic search across all processed contracts by running:
   ```bash
   python -m scripts.run_semantic_search "What are the rules regarding confidentiality?"
   ```
2. **Few-Shot Prompting**: 
   A robust few-shot prompting mechanism is included to improve clause extraction. You can run the pipeline in few-shot mode by appending the `--prompt-variant few_shot` flag to the pipeline command to compare performance against the zero-shot baseline.
