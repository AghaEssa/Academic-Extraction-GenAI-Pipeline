# Final Research Report: Academic Information Extraction Pipeline (v2)

**Author & Owner:** Agha Essa Khan — Principal Researcher & Project Owner

**Date:** 2026-02-05

## Abstract
This report benchmarks multiple Large Language Models (LLMs) for extracting structured academic information from research abstracts. It summarizes methods, prompting strategies, and strict keyword-based evaluation results.

## Contents
- Executive Summary
- Methodology
- Results Comparison
- Key Observations
- Conclusion
- Contact & Citation

## 1. Executive Summary
This study benchmarks the capability of Large Language Models (LLMs) to extract structured data (Problem, Objective, Methodology, Metrics, Findings) from academic abstracts. 

**v2 Update Findings:**
The introduction of **Groq (Llama 3.3 70B)** has significantly altered the landscape. Groq's performance (**F1: 0.587**) is statistically comparable to **GPT-4o (F1: 0.593)**, offering a viable, high-speed open-source alternative to proprietary models. Gemini 1.5 Flash and LLaMA 3.1 8B lag behind in complex information extraction tasks but remain useful for lightweight applications.

## 2. Methodology
The pipeline evaluates models using strict keyword matching (F1-Score) against a human-annotated Gold Standard dataset.

### Models Evaluated
1.  **GPT-4o** (OpenAI)
2.  **Groq Llama 3.3 70B** (Groq)
3.  **Gemini 1.5 Flash** (Google)
4.  **LLaMA 3.1 8B** (HuggingFace)

### Prompting Strategies
- **Zero-Shot**: Direct instruction.
- **Few-Shot**: Including examples.
- **Persona**: Assigning an expert role.
- **Chain-of-Thought (CoT)**: Asking for step-by-step reasoning.
- **Combined**: Persona + Few-Shot, etc.

## 3. Results Comparison
The following table summarizes the **best F1-Score** achieved by each model across all techniques.

| Model | Best Technique | Precision | Recall | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-4o** | Persona + Few-Shot | 0.434 | 0.933 | **0.593** |
| **Groq-Llama3.3** | Zero-Shot | 0.488 | 0.737 | **0.587** |
| **Gemini 1.5** | Chain-of-Thought | 0.325 | 0.667 | **0.437** |
| **LLaMA 3.1 8B** | Zero-Shot | 0.397 | 0.439 | **0.417** |

### Key Observations
-   **GPT-4o vs. Groq**: GPT-4o leads marginally by **0.006** points in F1-score. However, Groq Llama 3.3 often yields higher precision, meaning it hallucinates fewer keywords, while GPT-4o has superior recall.
-   **Prompting Sensitivity**:
    -   **GPT-4o** benefits most from *Persona + Few-Shot*.
    -   **Groq** performs exceptionally well with simple *Zero-Shot* prompts, indicating strong base model alignment.
    -   **Gemini** struggles with strict JSON formatting in zero-shot settings and requires *Chain-of-Thought* to reliably extract structured data.

## 4. Conclusion
The v2 release successfully demonstrates that **open-source models (via Groq) have closed the gap with state-of-the-art proprietary models (GPT-4o)** for academic information extraction. 

**Recommendation:**
-   For **highest recall** and complex reasoning: Use **GPT-4o**.
-   For **speed, cost-efficiency, and near-SOTA performance**: Use **Groq Llama 3.3**.
-   **Gemini 1.5 Flash** is best reserved for tasks where volume/cost is the primary constraint over precision.
