# ============================================================
# LUỒNG 1: DEEP LEARNING SCORING
# ============================================================

import torch
import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from utils.helpers import calculate_ielts_scores

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------

MODEL_PATH = "./deberta"
MAX_SEQ_LENGTH = 512

CRITERIA = [
    "Task Achievement",
    "Coherence & Cohesion",
    "Vocabulary",
    "Grammar",
]

# ------------------------------------------------------------
# LOAD MODEL
# ------------------------------------------------------------

print("⏳ Loading DeBERTa model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True,
)

model.eval()

print("✅ DeBERTa model ready")
print(f"📌 Num labels: {model.config.num_labels}")


# ------------------------------------------------------------
# MAIN FUNCTION
# ------------------------------------------------------------


def run_flow1(essay_text: str, prompt_text: str) -> dict:
    """
    Chạy Luồng 1 - Chấm điểm essay bằng DeBERTa
    """

    full_input = f"{prompt_text}\n\n{essay_text}"

    print("🔹 Tokenizing input...")

    inputs = tokenizer(
        full_input,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_SEQ_LENGTH,
    )

    print("🔹 Running model inference...")

    with torch.no_grad():
        logits = model(**inputs).logits

    print("🔹 Processing scores...")

    # Convert tensor -> numpy
    scores = logits.squeeze().cpu().numpy()

    # Nếu model output scalar
    if np.isscalar(scores):
        scores = np.array([scores])

    # Flatten để tránh shape weird
    scores = np.array(scores).flatten()

    print(f"📌 Raw output shape: {scores.shape}")
    print(f"📌 Raw scores: {scores}")

    # Chỉ lấy 4 tiêu chí đầu
    scores = scores[:4]

    # Nếu thiếu score thì pad thêm
    if len(scores) < 4:
        scores = np.pad(scores, (0, 4 - len(scores)), constant_values=0)

    # Clamp về IELTS range
    scores = np.clip(scores, 0, 9)

    # --------------------------------------------------------
    # BUILD RAW SCORES
    # --------------------------------------------------------

    raw_scores = {
        criterion: round(float(score), 2) for criterion, score in zip(CRITERIA, scores)
    }

    # --------------------------------------------------------
    # CALCULATE IELTS SCORES
    # --------------------------------------------------------

    task = scores[0]
    coherence = scores[1]
    vocab = scores[2]
    grammar = scores[3]

    ielts_scores = calculate_ielts_scores(
        task,
        coherence,
        vocab,
        grammar,
    )

    print("✅ Flow 1 completed")

    return {
        "raw_scores": raw_scores,
        "ielts_scores": ielts_scores,
    }
