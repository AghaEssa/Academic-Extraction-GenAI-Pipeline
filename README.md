# 🔬 NLP-Academic Extraction & GenAI Model Comparison (v2)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![OpenAI](https://img.shields.io/badge/API-OpenAI-green.svg)](https://openai.com/)
[![Groq](https://img.shields.io/badge/API-Groq-orange.svg)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/API-Google%20Gemini-blueviolet.svg)](https://ai.google.dev/)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

**Author & Owner:** Agha Essa Khan — Principal Researcher & Project Owner  
**Last Updated:** August 2026

---

## 📌 Project Overview
This project evaluates the performance of multiple Large Language Models (LLMs) in extracting structured academic information from research abstracts. It compares proprietary models (**GPT-4o**, **Gemini 1.5**) against open-source models (**Groq-Llama 3.3**, **LLaMA 3.1**) using various advanced prompting strategies.

### ✨ Key Features:
- 🤖 **Multi-Model Support:** GPT-4o, Gemini 1.5 Flash, Groq (Llama 3.3 70B), and LLaMA 3.1 8B.
- 🎯 **Advanced Prompting:** Zero-Shot, Few-Shot, Chain-of-Thought (CoT), Persona-based, and Combined techniques.
- 📊 **Automated Evaluation:** Strict F1-Score, Precision, and Recall metrics evaluated against Gold Standard data.
- 📈 **Visualizations:** Automated generation of performance comparison plots and benchmarks.

---

# 🚀 What's New in v2
- ⚡ **Groq Integration:** Added Llama 3.3 70B via Groq for ultra-fast inference speed.
- 🎯 **High Performance:** Groq (Llama 3.3) achieves F1-scores comparable to GPT-4o (~0.59).
- 🧹 **Codebase Cleanup:** Removed deprecated legacy API dependencies.
- 📊 **Optimized Metrics:** Improved keyword extraction and evaluation metrics logic.

---

## 🛠 Tech Stack
| Domain | Technologies |
|---|---|
| **Languages** | Python 3.10+ |
| **AI Models & APIs** | OpenAI GPT-4o, Groq Llama-3.3, Google Gemini Flash, LLaMA 3.1 |
| **Data & Metrics** | Pandas, NumPy, scikit-learn, Matplotlib, Seaborn |

---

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
└── README.md                   # Project documentation
```

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root directory:
```env
OPENAI_API_KEY=your_openai_key_here
GOOGLE_API_KEY=your_gemini_key_here
GROQ_API_KEY=your_groq_key_here
HF_TOKEN=your_huggingface_token_here
```

### 3. Run Pipeline
```bash
python main_pipeline.py
```

---

## 📊 Performance Highlights
| Model | Best Technique | F1-Score |
|---|---|---|
| 🥇 **GPT-4o** | Persona + Few-Shot | **0.593** |
| 🥈 **Groq (Llama 3.3)** | Zero-Shot / Per+FS | **0.587** |
| 🥉 **Gemini 1.5** | Chain-of-Thought | **0.437** |
| 🏅 **LLaMA 3.1 8B** | Zero-Shot | **0.417** |

> *Note: GPT-4o and Groq are top contenders, proving open-source models hosted on specialized inference hardware can rival flagship proprietary LLMs.*

---

## 📬 Contact & Citation
- **Author:** Agha Essa Khan  
- **Email:** [aghaessa22jky@gmail.com](mailto:aghaessa22jky@gmail.com)  
- **GitHub:** [@AghaEssa](https://github.com/AghaEssa)

---
© 2026 **Agha Essa Khan** — All Rights Reserved. Final Version.
