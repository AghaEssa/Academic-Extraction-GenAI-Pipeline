# Academic Extraction & GenAI Model Comparison (v2)

**Author & Owner:** Agha Essa Khan — Principal Researcher & Project Owner

**Last updated:** 2026-02-05

## Table of Contents
- Overview
- What's New
- Tech Stack
- Project Structure
- Quick Start
- Performance Highlights
- Contact & Citation

## 📌 Project Overview
This project evaluates the performance of multiple Large Language Models (LLMs) in extracting structured academic information from research abstracts. It compares proprietary models (GPT-4o, Gemini 1.5) against open-source models (Groq-Llama 3.3, LLaMA 3.1) using various prompting strategies.

**Key Features:**
- **Multi-Model Support:** GPT-4o, Gemini 1.5 Flash, Groq (Llama 3.3 70B), LLaMA 3.1 8B.
- **Advanced Prompting:** Zero-Shot, Few-Shot, Chain-of-Thought (CoT), Persona-based, and combined techniques.
- **Automated Evaluation:** Strict F1-Score, Precision, and Recall metrics against Gold Standard data.
- **Visualizations:** Automated generation of performance comparison plots.

# 🚀 What's New in v2
- **Groq Integration:** Added Llama 3.3 70B via Groq for ultra-fast inference.
- **Performance:** Groq (Llama 3.3) achieves F1-scores comparable to GPT-4o (~0.59).
- **Cleanup:** Removed deprecated Cohere implementation.
- **optimized Metrics:** Improved keyword extraction evaluation logic.

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![OpenAI](https://img.shields.io/badge/API-OpenAI-green)
![Groq](https://img.shields.io/badge/API-Groq-orange)
![Gemini](https://img.shields.io/badge/API-Google%20Gemini-blueviolet)
![Pandas](https://img.shields.io/badge/Data-Pandas-150458)

## 📂 Project Structure
```
.
├── main_pipeline.py            # Core script for extraction & evaluation
├── requirements.txt            # Python dependencies
├── final_extraction_results.xlsx # Raw extraction outputs from all models
├── final_metrics.csv           # Calculated F1, Precision, Recall scores
├── Final_Research_Report.md    # Detailed analysis of results
├── plots/                      # Generated performance charts
│   ├── best_model_performance.png
│   └── technique_comparison.png
└── README.md                   # This file
```

## ⚡ Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure API keys by creating a `.env` file in the project root:

```env
OPENAI_API_KEY=your_key_here
GOOGLE_API_KEY=your_key_here
GROQ_API_KEY=your_key_here
HF_TOKEN=your_huggingface_token
```

3. Run the pipeline:

```bash
python main_pipeline.py
```

## 📊 Performance Highlights
| Model | Best Technique | F1-Score |
|-------|----------------|----------|
| **GPT-4o** | Persona + Few-Shot | **0.593** |
| **Groq (Llama 3.3)** | Zero-Shot / Per+FS | **0.587** |
| **Gemini 1.5** | Chain-of-Thought | 0.437 |
| **LLaMA 3.1 8B** | Zero-Shot | 0.417 |

*GPT-4o and Groq are the top contenders, showing that open-source models hosted on efficient hardware can rival flagship proprietary models.*

## Contact & Citation
- **Author:** Agha Essa Khan
- **Contact:** aghaessa22jky@gmail.com

If you use this work, please cite:

Agha Essa Khan (2026). "Academic Extraction & GenAI Model Comparison (v2)". Repository.

---
 
**Copyright:** © 2026 Agha Essa Khan — All rights reserved.
