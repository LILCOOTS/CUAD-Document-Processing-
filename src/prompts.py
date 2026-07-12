"""
prompts.py — Standardized LLM prompts for extraction and summarization.
"""

import json

# ---------------------------------------------------------------------------
# Clause Extraction
# ---------------------------------------------------------------------------

FEW_SHOT_EXAMPLES = {
    "exclusivity_clause": [
        {
            "chunk_text": "Supplier grants to Distributor the exclusive right to distribute the Products in the Territory.",
            "expected_output": {
                "clause_present": True,
                "extracted_text": "Supplier grants to Distributor the exclusive right to distribute the Products in the Territory.",
                "confidence_score": 0.95
            }
        },
        {
            "chunk_text": "This agreement does not restrict either party from developing competing products.",
            "expected_output": {
                "clause_present": False,
                "extracted_text": "",
                "confidence_score": 0.9
            }
        }
    ],
    "liability_clause": [
        {
            "chunk_text": "In no event shall either party be liable for any indirect, special, or consequential damages.",
            "expected_output": {
                "clause_present": True,
                "extracted_text": "In no event shall either party be liable for any indirect, special, or consequential damages.",
                "confidence_score": 0.98
            }
        }
    ],
    "termination_clause": [
        {
            "chunk_text": "Either party may terminate this Agreement upon 30 days written notice to the other party.",
            "expected_output": {
                "clause_present": True,
                "extracted_text": "Either party may terminate this Agreement upon 30 days written notice to the other party.",
                "confidence_score": 0.99
            }
        }
    ]
}

def get_extraction_user_prompt(chunk_text: str, clause_type: str, clause_description: str, prompt_variant: str = "zero_shot") -> str:
    """Returns the user prompt for extracting a clause, injecting few-shot examples if requested."""
    
    few_shot_context = ""
    if prompt_variant == "few_shot" and clause_type in FEW_SHOT_EXAMPLES:
        few_shot_context = "Here are some examples of what to extract (and what not to extract):\n\n"
        for i, ex in enumerate(FEW_SHOT_EXAMPLES[clause_type], 1):
            few_shot_context += f"Example {i} Input:\n{ex['chunk_text']}\n"
            few_shot_context += f"Example {i} Expected Output JSON:\n{json.dumps(ex['expected_output'], indent=2)}\n\n"
            
    return f"""{few_shot_context}Please analyze the following text from a contract and extract any '{clause_type}'.

Definition / Description of this clause type:
{clause_description}

Contract Text:
```text
{chunk_text}
```

Return only the JSON object. Do not invent text if the clause is not present.
"""

CLAUSE_EXTRACTION_SYSTEM = """You are a highly accurate legal AI assistant.
Your task is to analyze a chunk of text from a legal contract and determine if a specific clause is present.
You must be precise. If the clause is present, extract the exact text span from the chunk.
Do not rewrite, summarize, or alter the extracted text in any way. It must be an exact substring of the provided text chunk.
If the clause is not present, set 'present' to false and leave 'text' empty.
The 'explanation' field should be a short (one-line) plain-English summary of what the extracted clause means. If not present, explain briefly why.
"""

CLAUSE_EXTRACTION_PROMPT = """Review the following text chunk from a legal contract.
Look for the presence of a '{clause_name}'.

Definition / Description of this clause type:
{clause_description}

--- Text Chunk ---
{text_chunk}
--- End of Text Chunk ---

Does the text chunk contain a {clause_name}? Return the structured JSON output as requested.
"""

# ---------------------------------------------------------------------------
# Summarization
# ---------------------------------------------------------------------------

SUMMARIZATION_SYSTEM = """You are an expert legal assistant.
Your task is to summarize the key extracted clauses of a legal contract.
You must write a concise, professional summary.
"""

SUMMARIZATION_PROMPT = """Here are the extracted clauses from the contract '{contract_id}':

{extractions_text}

Please write a plain-English executive summary of these provisions.
The summary MUST be between {min_words} and {max_words} words long.
Do not add any preamble or concluding remarks outside the summary itself.
"""
