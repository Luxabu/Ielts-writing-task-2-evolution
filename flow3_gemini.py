# ============================================================
# LUỒNG 3: GEMINI - TỔNG HỢP VÀ RA QUYẾT ĐỊNH
# ============================================================

from google import genai
from google.genai import types
import json
import re
from config import GEMINI_API_KEY, GEMINI_MODEL
from prompts import get_prompt_analysis_template, get_final_decision_template

# Khởi tạo client
print("⏳ [Luồng 3] Đang khởi tạo Gemini...")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY != "YOUR_API_KEY_HERE" else None
print("✅ [Luồng 3] Gemini đã sẵn sàng")


def call_gemini(prompt_content: str) -> str:
    """Gọi Gemini API"""
    if client is None:
        print("❌ Gemini chưa được cấu hình API key")
        return "{}"
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt_content,
            config=types.GenerateContentConfig(temperature=0.3)
        )
        return response.text
    except Exception as e:
        print(f"❌ Lỗi gọi Gemini: {e}")
        return "{}"


def parse_json_response(response: str) -> dict:
    """Parse JSON từ response (có thể bị markdown bao quanh)"""
    try:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            response = json_match.group(0)
        return json.loads(response)
    except json.JSONDecodeError:
        print("❌ Không thể parse JSON")
        return {}


def analyze_prompt_with_gemini(prompt_text: str) -> dict:
    """Bước 0: Phân tích đề bài"""
    print("   [Luồng 3 - Bước 0] Đang phân tích đề bài...")
    response = call_gemini(get_prompt_analysis_template(prompt_text))
    result = parse_json_response(response)
    if not result:
        return {
            "essay_type": "discuss_both_views",
            "clauses": {
                "view_parents": ["parents should teach children"],
                "view_school": ["school is best place"]
            }
        }
    return result


def final_decision_with_gemini(
    essay_text: str, 
    prompt_text: str,
    luong1_scores: dict, 
    luong2_stats: dict,
    prompt_analysis: dict = None
) -> dict:
    """Bước cuối: Tổng hợp và ra quyết định"""
    print("   [Luồng 3 - Bước cuối] Đang tổng hợp...")
    
    if prompt_analysis is None:
        prompt_analysis = {}
    
    response = call_gemini(get_final_decision_template(
        essay_text=essay_text,
        prompt_text=prompt_text,
        luong1_scores=luong1_scores,
        luong2_stats=luong2_stats,
        prompt_analysis=prompt_analysis
    ))
    result = parse_json_response(response)
    
    # Fallback: dùng điểm từ Luồng 1
    if not result:
        return {
            "final_scores": luong1_scores,
            "adjustment_reason": "Gemini API error, using Luong 1 scores",
            "feedback_vietnamese": "Hệ thống đang gặp lỗi, vui lòng thử lại sau.",
            "confidence_percent": 50
        }
    return result