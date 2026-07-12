import pandas as pd
import json
import numpy as np
from pathlib import Path
import re
from config import CUAD_CATEGORY_MAP
import ast
from rouge_score import rouge_scorer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate():
    results_path = Path("outputs/results.csv")
    if not results_path.exists():
        logger.error("Results file not found at outputs/results.csv")
        return
        
    results_df = pd.read_csv(results_path)
    cuad_path = Path("data/raw/CUADv1.csv")
    if not cuad_path.exists():
        logger.error("CUAD gold file not found at data/raw/CUADv1.csv")
        return
        
    cuad_df = pd.read_csv(cuad_path)
    
    # We want to match contract_id with Filename stem.
    # In CUADv1.csv, Filename is like "CybergyHoldingsInc_20140520_10-Q_EX-10.27_8605784_EX-10.27_Affiliate Agreement.pdf"
    def to_contract_id(filename):
        stem = Path(filename).stem
        return re.sub(r"[^\w]", "_", stem).strip("_")
        
    cuad_df['contract_id'] = cuad_df['Filename'].apply(to_contract_id)
    
    report_lines = []
    report_lines.append("# Pipeline Evaluation Report")
    report_lines.append("")
    report_lines.append("## Overview")
    report_lines.append(f"Evaluated {results_df['contract_id'].nunique()} unique contracts.")
    report_lines.append("")
    
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    
    for variant in results_df['prompt_variant'].unique():
        variant_df = results_df[results_df['prompt_variant'] == variant]
        
        report_lines.append(f"## Variant: {variant}")
        report_lines.append("")
        
        for clause_type, cuad_categories in CUAD_CATEGORY_MAP.items():
            # Calculate Gold Presence
            # A clause is present in gold if ANY of its mapped CUAD categories has a valid Answer
            def has_valid_answer(row, cat):
                col = f"{cat}-Answer" if f"{cat}-Answer" in row else f"{cat}- Answer"
                if col not in row: return False
                ans = str(row[col]).strip()
                return ans != '[]' and ans != 'nan' and ans != ''

            gold_present = cuad_df.apply(lambda row: any(has_valid_answer(row, cat) for cat in cuad_categories), axis=1)
            temp_cuad = cuad_df[['contract_id']].copy()
            temp_cuad['gold_present'] = gold_present
            
            # For span quality, collect all answers for the mapped categories
            def get_gold_answers(row):
                answers = []
                for cat in cuad_categories:
                    if has_valid_answer(row, cat):
                        col = f"{cat}-Answer" if f"{cat}-Answer" in row else f"{cat}- Answer"
                        ans_str = str(row[col])
                        try:
                            # It's a string representation of a list: "['Answer 1', 'Answer 2']"
                            ans_list = ast.literal_eval(ans_str)
                            if isinstance(ans_list, list):
                                answers.extend(ans_list)
                            else:
                                answers.append(str(ans_list))
                        except (ValueError, SyntaxError):
                            # Fallback if not a list
                            answers.append(ans_str)
                return " ".join(answers)
                
            temp_cuad['gold_text'] = cuad_df.apply(get_gold_answers, axis=1)
            
            merged = pd.merge(variant_df, temp_cuad, on='contract_id', how='inner')
            if len(merged) == 0:
                logger.warning(f"No matching contracts found for variant {variant} and clause type {clause_type}")
                continue
                
            y_true = merged['gold_present'].astype(bool)
            pred_col = f"{clause_type.split('_')[0]}_present"
            y_pred = merged[pred_col].astype(str).str.lower() == 'true'
            
            # Safe division for Precision, Recall, F1
            tp = (y_true & y_pred).sum()
            fp = (~y_true & y_pred).sum()
            fn = (y_true & ~y_pred).sum()
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            # ROUGE-L on True Positives
            rouge_scores = []
            tp_df = merged[y_true & y_pred]
            for _, row in tp_df.iterrows():
                pred_text = str(row[clause_type])
                gold_text = str(row['gold_text'])
                if pred_text and gold_text and pred_text.lower() != 'nan' and gold_text.lower() != 'nan':
                    scores = scorer.score(gold_text, pred_text)
                    rouge_scores.append(scores['rougeL'].fmeasure)
                    
            avg_rouge_l = np.mean(rouge_scores) if rouge_scores else 0.0
            
            report_lines.append(f"### {clause_type}")
            report_lines.append(f"- **Precision:** {precision:.3f}")
            report_lines.append(f"- **Recall:** {recall:.3f}")
            report_lines.append(f"- **F1 Score:** {f1:.3f}")
            report_lines.append(f"- **ROUGE-L (F-measure on True Positives):** {avg_rouge_l:.3f}")
            report_lines.append("")
            
    out_dir = Path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.md"
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))
        
    logger.info(f"Evaluation completed. Report written to {report_path}.")

if __name__ == "__main__":
    evaluate()
