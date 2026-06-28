# ============================================================
# CẤU HÌNH HỆ THỐNG
# ============================================================

import os

# Gemini API
GEMINI_API_KEY = os.environ.get(
    "GEMINI_API_KEY", ""
)
GEMINI_MODEL = "gemini-2.5-flash"

# Các hằng số cho Luồng 2
EXCLUDED_POS = {
    ".",
    ",",
    ":",
    "(",
    ")",
    '""',
    "''",
    "HYPH",
    "POS",
    "DT",
    "WDT",
    "IN",
    "PRP",
    "PRP$",
    "WP",
    "WP$",
    "TO",
    "CC",
    "MD",
    "CD",
    "SP",
    "_SP",
    "EX",
    "RP",
    "UH",
}

ENTITY_TYPES_TO_SKIP = {"PERSON", "GPE", "LOC", "ORG", "MONEY", "DATE", "TIME", "NORP"}

# Ngưỡng similarity
OFF_TOPIC_THRESHOLD = 0.40
PROMPT_COVERAGE_THRESHOLD = 0.45
