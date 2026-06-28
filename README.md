# IELTS Writing Task 2 Scoring System (Hybrid Approach)

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Deep Learning](https://img.shields.io/badge/DL-DeBERTa-red?style=flat-square&logo=pytorch&logoColor=white)](https://huggingface.co/docs/transformers/model_doc/deberta-v2)
[![NLP](https://img.shields.io/badge/NLP-spaCy%20%26%20Transformers-green?style=flat-square&logo=scipy&logoColor=white)](https://spacy.io/)
[![LLM](https://img.shields.io/badge/LLM-Gemini-orange?style=flat-square&logo=google-gemini&logoColor=white)](https://ai.google.dev/)
[![UI](https://img.shields.io/badge/UI-Gradio-ff5a00?style=flat-square&logo=gradio&logoColor=white)](https://gradio.app/)

The IELTS Writing Task 2 scoring system combines Deep Learning, Natural Language Processing (NLP Heuristics), and a Large Language Model (Gemini) to provide accurate scores and detailed feedback for learners.

---

## System Architecture Overview

The system is designed with a **3-Flow Hybrid Pipeline** (3-Flow Architecture):

```mermaid
graph TD
    A[Input: Prompt & Essay] --> B[Step 0: Prompt Analysis - Gemini API]
    B -->|Requirements, Topic, Keywords| C[Flow 2: Heuristic Analysis - NLP]
    A --> D[Flow 1: Deep Learning Scoring - DeBERTa]
    C -->|Objective Statistical Data| E[Flow 3: Aggregation & Decision Making - Gemini API]
    D -->|Initial Predicted Scores| E
    E --> F[Output: Official Scores & Detailed Vietnamese Feedback]
```

### 1. Flow 1: Deep Learning Scoring ([flow1_deberta.py](file:///d:/05-06_HK2/nlp/Hybrid/flow1_deberta.py))
*   **Model**: Uses a Sequence Classification model based on the **DeBERTa** architecture, stored locally in the [deberta](file:///d:/05-06_HK2/nlp/Hybrid/deberta) directory.
*   **How it works**: 
    *   The input is a combination of the Prompt and the Essay.
    *   The model performs regression to predict scores for the 4 official IELTS grading criteria simultaneously:
        1.  **Task Achievement (TA)**
        2.  **Coherence & Cohesion (CC)**
        3.  **Lexical Resource (LR)**
        4.  **Grammatical Range & Accuracy (GRA)**
    *   Output scores are bounded within the range of 0.0 to 9.0.

### 2. Flow 2: Heuristic Analysis & Semantic Measurement ([flow2_heuristic.py](file:///d:/05-06_HK2/nlp/Hybrid/flow2_heuristic.py))
This flow objectively calculates linguistic metrics and writing structure using traditional NLP tools and Sentence Embeddings:
*   **Grammar Analysis**:
    *   Uses `language_tool_python` to detect and count grammar and spelling errors.
    *   The system includes a smart filter using Named Entity Recognition (NER) and POS tagging (`SpaCy`) to eliminate false positive spelling errors (such as country names, personal names, and locations).
*   **Vocabulary Measurement (CEFR)**:
    *   Uses the `cefrpy` library and `SpaCy` parser to assign vocabulary levels based on the Common European Framework of Reference for Languages (CEFR: A1 to C2).
    *   Provides statistical distribution of vocabulary levels in the essay and calculates the **average CEFR score** for the entire writing.
*   **Coherence & Focus Measurement (Sentence Embeddings - MiniLM)**:
    *   Uses the `sentence-transformers/all-MiniLM-L6-v2` model to convert sentences into feature vectors (embeddings).
    *   **Paragraph Focus**: Calculates semantic similarity (Cosine Similarity) between supporting sentences in a paragraph and the topic sentence (usually the first sentence) to detect off-topic sentences.
    *   **Paragraph Flow**: Measures semantic correlation between topic sentences of adjacent body paragraphs.
    *   **Prompt Coverage**: Measures semantic similarity between body paragraphs and each extracted prompt requirement.
*   **Introduction & Conclusion Analysis**:
    *   **Introduction**: Evaluates length, paraphrasing capability (based on low vocabulary overlap but high semantic similarity), and detects the presence of a Thesis Statement.
    *   **Conclusion**: Evaluates the presence of signaling transition words (such as *in conclusion, to sum up*), main points summarization, and future recommendations/predictions.
    *   **Intro-Conclusion Consistency**: Measures similarity in perspective and meaning between the Introduction and Conclusion to ensure argumentative consistency throughout the essay.

### 3. Flow 3: Aggregation and Decision Making by LLM ([flow3_gemini.py](file:///d:/05-06_HK2/nlp/Hybrid/flow3_gemini.py))
The **Gemini-2.5-Flash** model acts as the "core grader":
*   **Step 0**: Analyzes the prompt to determine the essay type (Agree/Disagree, Discuss both views, Advantages/Disadvantages, etc.), main topic, key requirements to discuss, and important keywords.
*   **Final Step**: Receives the reference scores from **DeBERTa (Flow 1)** and the objective data report from **Heuristics (Flow 2)**. Gemini synthesizes this information, makes the final grading decision (reserving the right to adjust DeBERTa scores based on grammar errors and CEFR data from Flow 2), and generates detailed feedback in Vietnamese.

---

## Project Directory Structure

*   [deberta/](file:///d:/05-06_HK2/nlp/Hybrid/deberta) - Contains the weights and configuration for the fine-tuned DeBERTa model.
*   [data/](file:///d:/05-06_HK2/nlp/Hybrid/data)
    *   [ielts_writing_dataset_task2.csv](file:///d:/05-06_HK2/nlp/Hybrid/data/ielts_writing_dataset_task2.csv) - Original IELTS dataset.
    *   [ielts_writing_dataset_task2_predicted.csv](file:///d:/05-06_HK2/nlp/Hybrid/data/ielts_writing_dataset_task2_predicted.csv) - Output dataset containing grading results.
    *   [samples.py](file:///d:/05-06_HK2/nlp/Hybrid/data/samples.py) - Contains sample IELTS prompts and Band 6.5 essays for quick testing.
*   [utils/](file:///d:/05-06_HK2/nlp/Hybrid/utils)
    *   [helpers.py](file:///d:/05-06_HK2/nlp/Hybrid/utils/helpers.py) - Helper functions (IELTS band score rounding rules).
*   [app.py](file:///d:/05-06_HK2/nlp/Hybrid/app.py) - Web UI (built with Gradio).
*   [config.py](file:///d:/05-06_HK2/nlp/Hybrid/config.py) - System configuration file (API keys, similarity thresholds).
*   [flow1_deberta.py](file:///d:/05-06_HK2/nlp/Hybrid/flow1_deberta.py) - Execution code for Flow 1 (Deep Learning).
*   [flow2_heuristic.py](file:///d:/05-06_HK2/nlp/Hybrid/flow2_heuristic.py) - Execution code for Flow 2 (NLP Heuristics & Sentence Transformer).
*   [flow3_gemini.py](file:///d:/05-06_HK2/nlp/Hybrid/flow3_gemini.py) - Gemini API interaction code (Analysis & Synthesis).
*   [main.py](file:///d:/05-06_HK2/nlp/Hybrid/main.py) - Entry point to launch the integrated pipeline.
*   [prompts.py](file:///d:/05-06_HK2/nlp/Hybrid/prompts.py) - System & User Prompt templates for Gemini.
*   [requirements.txt](file:///d:/05-06_HK2/nlp/Hybrid/requirements.txt) - Project library dependencies.

---

## Score Calculation & Rounding Rules

The Overall Band Score is calculated by averaging the scores of the 4 individual criteria and rounding according to standard IELTS guidelines:
*   If the decimal part $< 0.25$ $\rightarrow$ Round down to the nearest whole band (e.g., $6.125 \rightarrow 6.0$).
*   If $0.25 \le$ decimal part $< 0.75$ $\rightarrow$ Round to the nearest $.5$ band (e.g., $6.25 \rightarrow 6.5$ or $6.6 \rightarrow 6.5$).
*   If the decimal part $\ge 0.75$ $\rightarrow$ Round up to the next whole band (e.g., $6.75 \rightarrow 7.0$ or $6.875 \rightarrow 7.0$).

These rules are implemented in the `round_band_score` function within [helpers.py](file:///d:/05-06_HK2/nlp/Hybrid/utils/helpers.py).

---

## Installation & Usage Guide

### 1. Environment Setup
Make sure you have Python installed (recommended version $\ge 3.9$). Install the required libraries using:

```bash
pip install -r requirements.txt
```

*Note: After installing, you need to download the English language model for `spaCy`:*
```bash
python -m spacy download en_core_web_sm
```

### 2. Configure Gemini API Key
Open [config.py](file:///d:/05-06_HK2/nlp/Hybrid/config.py) and fill in your API Key in the `GEMINI_API_KEY` variable, or set it as a system environment variable:

```powershell
# On Windows PowerShell
$env:GEMINI_API_KEY="YOUR_ACTUAL_API_KEY"
```

### 3. Run CLI Test
You can test the 3-flow integrated grading pipeline with the sample prompts and essays in the `data/samples.py` file by running:

```bash
python main.py
```

Detailed scoring results along with feedback from Gemini will be displayed directly in your terminal.

### 4. Launch Web UI (Gradio)
To use the system with a graphical interface, start the web application by running [app.py](file:///d:/05-06_HK2/nlp/Hybrid/app.py):

```bash
python app.py
```

Upon successful startup, the interface will be accessible at: [http://127.0.0.1:7860](http://127.0.0.1:7860). The Gradio interface features custom styled CSS, allowing users to enter a prompt, paste an essay, and click "Score" to receive visual grading results and feedback in Vietnamese.

---

## Detailed Output Data Schema for Gemini (JSON Schema)

During the final grading step, Gemini returns a structured JSON object as defined below for application integration:

```json
{
  "final_scores": {
    "Task Achievement": 6.5,
    "Coherence & Cohesion": 6.0,
    "Vocabulary": 7.0,
    "Grammar": 6.5,
    "Overall": 6.5
  },
  "adjustment_reason": "Detailed explanation of why scores were adjusted or agreed upon from DeBERTa...",
  "feedback_vietnamese": "The essay has clear viewpoints, however, the second body paragraph contains some off-topic sentences (low focus score). Regarding grammar, it is necessary to limit verb conjugation errors...",
  "confidence_percent": 90
}
```
