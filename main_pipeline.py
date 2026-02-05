#!/usr/bin/env python3
"""
main_pipeline.py

End-to-end pipeline for Academic Information Extraction.
Integrates Gemini, GPT, LLaMA, and Groq (Cohere Removed).
Evaluates using Precision, Recall, and F1-score across multiple prompting techniques.
"""

import os
import re
import time
import json
import pandas as pd
import requests
import numpy as np
import warnings
import matplotlib.pyplot as plt
from typing import List, Optional, Dict, Callable
from dotenv import load_dotenv

# AI Providers
import google.generativeai as genai
try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
try:
    from groq import Groq
except ImportError:
    Groq = None

# Metrics
from sklearn.metrics import precision_score, recall_score, f1_score

# Load environment variables
load_dotenv()

# ---------- Configuration ----------
DATASET_PATH = os.environ.get("DATASET_PATH", "DATASET SE Domain.xlsx")
TEMPERATURE = float(os.environ.get("OPENAI_TEMPERATURE", "0.2"))
RATE_SLEEP = float(os.environ.get("OPENAI_RATE_SLEEP", "1.0"))
MAX_RETRIES = int(os.environ.get("MAX_RETRIES", "3"))
RETRY_BASE_SECONDS = float(os.environ.get("RETRY_BASE_SECONDS", "5.0"))
MAX_ROWS = 2  # Set to 0 for all rows, 5 for testing

# API Keys
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
HF_TOKEN = os.environ.get("HF_TOKEN")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")

# Models
# Models
OPENAI_MODEL = "gpt-4o" # Latest available stable version (GPT-5 is not public)
GEMINI_MODEL = "gemini-1.5-flash"
GROQ_MODEL = "llama-3.3-70b-versatile" # Groq hosted model
HF_LLAMA_MODEL = os.environ.get("HF_LLAMA_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# ... (omitted lines)



# ---------- Clients Setup ----------
# Gemini
if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
    except Exception as e:
        print(f"[WARN] Gemini Config Error: {e}")

# OpenAI
oa_client = None
if OPENAI_API_KEY and OpenAI:
    oa_client = OpenAI(api_key=OPENAI_API_KEY)

# Groq
groq_client = None
if GROQ_API_KEY and Groq:
    groq_client = Groq(api_key=GROQ_API_KEY)

# HuggingFace
HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"

# ---------- Utilities ----------
def _retry_call(fn: Callable[[], str]) -> str:
    attempt = 0
    while True:
        try:
            out = fn()
            if RATE_SLEEP > 0: time.sleep(RATE_SLEEP)
            return out
        except Exception as e:
            msg = str(e).lower()
            if "404" in msg or "not found" in msg or "bad request" in msg:
                print(f"[ERROR] Permanent error: {e}")
                return f"[ERROR: {e}]"
            
            attempt += 1
            if attempt > MAX_RETRIES:
                return f"[ERROR after {MAX_RETRIES} retries: {e}]"
            sleep_s = RETRY_BASE_SECONDS * (2 ** (attempt - 1))
            print(f"[WARN] Retrying ({attempt}/{MAX_RETRIES})... Error: {e}")
            time.sleep(sleep_s)

# ---------- Prompting Strategies ----------
def build_prompt(abstract: str, technique: str) -> str:
    """
    Constructs prompts based on the selected technique.
    Techniques:
      1. Zero-Shot: Direct instruction, no examples.
      2. Persona: Role definition + instructions.
      3. Combined: Persona + Few-Shot example.
    """
    base_instruction = (
        "Analyze the following abstract and extract key information into a strict JSON format.\n"
        "Output ONLY raw JSON (no markdown fences) with these exact keys:\n"
        "- problem_statement\n"
        "- objective\n"
        "- methodology\n"
        "- metrics\n"
        "- findings_summary\n"
        "- keywords (Extract top 5-7 specific technical keywords)\n"
    )
    
    persona_text = "You are an expert academic research assistant specializing in Software Engineering.\n"
    
    example_text = (
        "Example:\n"
        "TEXT: We propose a Genetic Algorithm (GA) for the Traveling Salesperson Problem (TSP). Tested on TSPLIB, it achieved 99% accuracy.\n"
        'OUTPUT: {"problem_statement": "TSP complexity", "objective": "Optimize TSP solution", "methodology": "Genetic Algorithm", "metrics": "Accuracy", "findings_summary": "99% accuracy on TSPLIB", "keywords": "Genetic Algorithm, TSP, TSPLIB, Optimization"}\n\n'
    )
    
    cot_instruction = "Think step-by-step to identify the key information before formatting it into JSON. Your thought process should not be in the output, only the JSON.\n"

    # --- Components ---
    # 1. Zero-Shot
    if technique == "Zero-Shot":
        return f"{base_instruction}\nTEXT:\n{abstract}\nOUTPUT:"
    
    # 2. Persona (Individual) - Same as Persona+Zero-Shot but listed efficiently to match supervisor request
    elif technique == "Persona":
        return f"{persona_text}\n{base_instruction}\nTEXT:\n{abstract}\nOUTPUT:"

    # 3. Few-Shot (Individual)
    elif technique == "Few-Shot":
        return f"{base_instruction}\n{example_text}TEXT:\n{abstract}\nOUTPUT:"
    
    # 4. Chain-of-Thought (Individual)
    elif technique == "Chain-of-Thought":
        return f"{base_instruction}\n{cot_instruction}\nTEXT:\n{abstract}\nOUTPUT:"

    # --- Combined ---
    # 5. Persona + Zero-Shot (Same structure as 'Persona' but explicitly labelled)
    elif technique == "Persona+Zero-Shot":
        return f"{persona_text}\n{base_instruction}\nTEXT:\n{abstract}\nOUTPUT:"

    # 6. Persona + Few-Shot
    elif technique == "Persona+Few-Shot":
        return f"{persona_text}\n{base_instruction}\n{example_text}TEXT:\n{abstract}\nOUTPUT:"

    # 7. Persona + Chain-of-Thought
    elif technique == "Persona+Chain-of-Thought":
        return f"{persona_text}\n{base_instruction}\n{cot_instruction}\nTEXT:\n{abstract}\nOUTPUT:"
    
    # 8. Few-Shot + Chain-of-Thought
    elif technique == "Few-Shot+Chain-of-Thought":
        return f"{base_instruction}\n{example_text}{cot_instruction}\nTEXT:\n{abstract}\nOUTPUT:"
    
    return f"{base_instruction}\nTEXT:\n{abstract}\nOUTPUT:" # Fallback

def clean_json_response(response_text: str) -> str:
    """
    Cleans model output to ensure valid JSON parsing.
    Removes markdown code blocks (```json ... ```) and leading/trailing whitespace.
    """
    cleaned = response_text.strip()
    # Remove markdown code blocks if present
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()

# ---------- Model Callers ----------
def call_gpt(prompt: str) -> str:
    if not oa_client: return "[SKIP]"
    def _do():
        resp = oa_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE
        )
        return clean_json_response(resp.choices[0].message.content)
    return _retry_call(_do)

def call_gemini(prompt: str) -> str:
    if not GOOGLE_API_KEY: return "[SKIP]"
    
    # Try multiple models including legacy for compatibility
    # Optimized: Try 'flash-latest' first as it may be 1.5 (faster/less limited) than 2.0
    models_to_try = ["gemini-flash-latest", "gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-pro-latest"]
    
    # Enhanced prompt wrapper for Gemini to enforce JSON
    gemini_prompt = prompt + "\n\nIMPORTANT: Return raw JSON only. Do not use Markdown formatting."

    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GOOGLE_API_KEY}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": gemini_prompt}]}],
            "generationConfig": {"temperature": TEMPERATURE}
        }
        
        # Internal Retry Loop for Rate Limits (429)
        for attempt in range(MAX_RETRIES + 1):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=30)
                
                if resp.status_code == 200:
                    text = resp.json()['candidates'][0]['content']['parts'][0]['text']
                    return clean_json_response(text)
                
                if resp.status_code == 429:
                    # Rate Limit - Wait and Retry
                    wait_time = (2 ** attempt) * 2 # Exponential backoff: 2, 4, 8s
                    print(f"[WARN] Gemini {model_name} Rate Limit (429). Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                    
                if resp.status_code in [400, 404]:
                     # Permanent error for this model, break internal loop to try next model
                    print(f"[WARN] Gemini {model_name} failed ({resp.status_code}). Trying next model...")
                    break
                
                resp.raise_for_status()
                
            except Exception as e:
                print(f"[WARN] Gemini {model_name} Error: {e}")
                # If it's a connection error, maybe retry? For now, break to next model
                break
            
    return "[ERROR: All Gemini models failed]"

def call_groq(prompt: str) -> str:
    if not groq_client: return "[SKIP]"
    def _do():
        chat_completion = groq_client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=GROQ_MODEL,
        )
        return clean_json_response(chat_completion.choices[0].message.content)
    return _retry_call(_do)

def call_llama(prompt: str) -> str:
    if not HF_TOKEN: return "[SKIP]"
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "model": HF_LLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": TEMPERATURE,
        "max_tokens": 1024
    }
    def _do():
        r = requests.post(HF_CHAT_URL, headers=headers, json=payload, timeout=60)
        r.raise_for_status()
        return clean_json_response(r.json()['choices'][0]['message']['content'])
    return _retry_call(_do)

PROVIDERS = {
    "GPT-4o": call_gpt,
    "Gemini": call_gemini,
    "Groq-Llama3.3-70b": call_groq,
    "LLaMA-3.1-8B": call_llama
}

# ---------- Evaluation Logic ----------
def evaluate_keywords_strict(preds: List[str], truths: List[str]):
    """
    Robust comparison of extracted keywords vs Gold Values.
    Returns Precision, Recall, F1-Score ONLY.
    """
    import difflib
    
    STOPWORDS = {
        "the", "a", "of", "and", "in", "to", "for", "with", "on", "at", "by", "from", 
        "paper", "study", "process", "result", "analysis", "system", "model", "proposed", 
        "using", "based", "approach", "method", "algorithm", "keywords", "extract", "output", "json",
        "problem_statement", "objective", "methodology", "metrics", "limitations", "findings_summary",
        "title", "doc_id", "year"
    }

    def clean_and_tokenize(text):
        text = str(text).lower()
        # Attempt to parse as JSON first
        try:
            # Simple cleanup for common JSON errors
            text_json = text.replace("'", '"')
            if "{" in text_json:
                start = text_json.find("{")
                end = text_json.rfind("}") + 1
                json_str = text_json[start:end]
                j = json.loads(json_str)
                combined = []
                for k, v in j.items():
                    if isinstance(v, str): combined.append(v)
                    elif isinstance(v, list): combined.extend([str(x) for x in v])
                text = " ".join(combined)
        except:
             # Fallback: Just tokenize the raw text if JSON fails
             pass
        
        tokens = re.findall(r"\w+", text)
        clean_tokens = set()
        for t in tokens:
            if len(t) > 2 and t not in STOPWORDS:
                clean_tokens.add(t)
        return clean_tokens

    def is_match(pred_token, truth_set):
        if pred_token in truth_set: return True
        if len(pred_token) > 4:
            for t in truth_set:
                if pred_token in t or t in pred_token:
                    return True
        matches = difflib.get_close_matches(pred_token, truth_set, n=1, cutoff=0.85)
        return bool(matches)

    tp_total, fp_total, fn_total = 0, 0, 0

    for p_raw, t_raw in zip(preds, truths):
        p_set = clean_and_tokenize(p_raw)
        t_set = clean_and_tokenize(t_raw)
        
        row_tp = 0
        for p in p_set:
            if is_match(p, t_set):
                row_tp += 1
        
        row_fp = len(p_set) - row_tp
        
        row_fn = 0
        for t in t_set:
            if not is_match(t, p_set):
                row_fn += 1

        tp_total += row_tp
        fp_total += row_fp
        fn_total += row_fn

    precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1-Score": round(f1, 3)
    }

# ---------- Reporting & Visualization ----------
def generate_viz_and_report(metrics_df: pd.DataFrame):
    if not os.path.exists("plots"): os.makedirs("plots")
    
    # 1. Bar Chart - Best Technique per Model
    best_per_model = metrics_df.loc[metrics_df.groupby("Model")["F1-Score"].idxmax()]
    
    plt.figure(figsize=(10, 6))
    bar_data = best_per_model.set_index("Model")[["Precision", "Recall", "F1-Score"]]
    bar_data.plot(kind="bar", color=["#4c72b0", "#55a868", "#c44e52"], edgecolor="black", rot=0)
    plt.title("Best Model Performance (F1-Optimized)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # LEGEND MOVED TO BOTTOM AS REQUESTED
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    
    plt.tight_layout()
    plt.savefig("plots/best_model_performance.png")
    plt.close()
    
    # 2. Technique Comparison Chart
    plt.figure(figsize=(14, 11)) 
    pivot_df = metrics_df.pivot(index="Model", columns="Technique", values="F1-Score")
    pivot_df.plot(kind="bar", edgecolor="black", rot=30) 
    plt.title("Impact of Prompting Techniques (F1-Score)")
    plt.ylabel("F1-Score")
    plt.ylim(0, 1.05)
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    
    # Bottom margin optimized to contain legend
    plt.subplots_adjust(bottom=0.35)
    
    # Legend centered safely (Raised slightly to avoid bottom cutoff)
    plt.legend(title="Technique", loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=4)
    
    plt.savefig("plots/technique_comparison.png")
    plt.close()

    print("Generated plots in /plots folder.")

# ---------- Main Pipeline ----------
def main():
    print("=== Updated Academic Extraction Pipeline (Groq Enabled) ===")
    
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: Dataset {DATASET_PATH} not found.")
        return
    
    try:
        xl = pd.ExcelFile(DATASET_PATH)
        sheet_name = next((s for s in xl.sheet_names if "annotated" in s.lower() or "data" in s.lower()), xl.sheet_names[0])
        for s in xl.sheet_names:
            if "documentation" not in s.lower():
                sheet_name = s
                break
        
        print(f"Loading Sheet: {sheet_name}")
        df = pd.read_excel(DATASET_PATH, sheet_name=sheet_name)
        
        df.columns = [str(c).strip() for c in df.columns]
        abstract_col = next((c for c in df.columns if "abstract" in c.lower()), None)
        if not abstract_col:
             lens = df.map(lambda x: len(str(x))).mean()
             abstract_col = lens.idxmax()
             
        truth_col = next((c for c in df.columns if any(x in c.lower() for x in ["gold", "truth", "keyword"])), None)
        
        print(f"Abstract Column: {abstract_col}")
        print(f"Gold Values Column: {truth_col}")
    except Exception as e:
        print(f"ERROR Loading Excel: {e}")
        return
    
    if not truth_col:
        print("CRITICAL ERROR: No Gold Values column found!")
        return

    if MAX_ROWS > 0:
        df = df.head(MAX_ROWS)
        print(f"DEBUG: Running on first {MAX_ROWS} rows only.")
    
    results = []
    TECHNIQUES = [
        "Zero-Shot", 
        "Persona", 
        "Few-Shot", 
        "Chain-of-T",
        "Per + Z-S",
        "Per + F-S",
        "Per + C-o-T",
        "F-S + C-o-T"
    ]
    
    print(f"Processing {len(df)} records with {len(PROVIDERS)} models x {len(TECHNIQUES)} techniques...")
    
    for idx, row in df.iterrows():
        abstract = str(row[abstract_col])
        truth = str(row[truth_col])
        
        for tech in TECHNIQUES:
            prompt = build_prompt(abstract, tech)
            
            for name, func in PROVIDERS.items():
                print(f"  > Row {idx+1} | {tech} | {name}...")
                resp = func(prompt)
                
                res_item = {
                    "RowID": idx,
                    "Abstract": abstract, 
                    "Gold Values": truth,
                    "Model": name,
                    "Technique": tech,
                    "Extraction": resp
                }
                results.append(res_item)
    
    # 3. Save Raw Results
    res_df = pd.DataFrame(results)
    res_df.to_excel("final_extraction_results.xlsx", index=False)
    
    # 4. Evaluate
    eval_metrics = []
    
    # Group by Model + Technique
    grouped = res_df.groupby(["Model", "Technique"])
    
    for (model, tech), group in grouped:
        preds = group["Extraction"].fillna("").astype(str).tolist()
        truths = group["Gold Values"].fillna("").astype(str).tolist()
        
        m = evaluate_keywords_strict(preds, truths)
        m["Model"] = model
        m["Technique"] = tech
        eval_metrics.append(m)
    
    metrics_df = pd.DataFrame(eval_metrics)
    metrics_df = metrics_df[["Model", "Technique", "Precision", "Recall", "F1-Score"]]
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS (Precision, Recall, F1 -- NO Accuracy)")
    print("="*60)
    try:
        print(metrics_df.sort_values(by=["Model", "Technique"]).to_markdown(index=False))
    except (ImportError, AttributeError):
        print(metrics_df.sort_values(by=["Model", "Technique"]))
    
    metrics_df.to_excel("final_metrics.xlsx", index=False)
    metrics_df.to_csv("final_metrics.csv", index=False)
    
    # 5. Conclusion & Viz
    generate_viz_and_report(metrics_df)
    print("="*60)

if __name__ == "__main__":
    main()
