# ============================================================
# MAIN - ĐIỀU PHỐI 3 LUỒNG
# ============================================================

from flow1_deberta import run_flow1
from flow2_heuristic import run_flow2, close_grammar_tool
from flow3_gemini import analyze_prompt_with_gemini, final_decision_with_gemini
from data.samples import SAMPLE_PROMPT, SAMPLE_ESSAY


def run_full_pipeline(essay_text: str, prompt_text: str, use_gemini: bool = True):
    """
    Chạy toàn bộ pipeline 3 luồng

    Args:
        essay_text: Bài luận của thí sinh
        prompt_text: Đề bài
        use_gemini: Có dùng Gemini để phân tích đề và tổng hợp không
    """
    print("\n" + "=" * 60)
    print("🚀 IELTS SCORING SYSTEM - 3 LUỒNG")
    print("=" * 60)

    # ========== BƯỚC 0: PHÂN TÍCH ĐỀ (Gemini) ==========
    if use_gemini:
        print("\n📋 [Bước 0] Phân tích đề bài...")
        prompt_analysis = analyze_prompt_with_gemini(prompt_text)
        essay_type = prompt_analysis.get("essay_type", "unknown")
        clauses = prompt_analysis.get("clauses", {})
        print(f"   ✅ Dạng bài: {essay_type}")
        print(f"   📌 Các vế: {list(clauses.keys())}")

        # Chuyển clauses sang dạng {tên: keyword_first} cho Luồng 2
        prompt_clauses = {}
        for name, keywords in clauses.items():
            if isinstance(keywords, list):
                prompt_clauses[name] = keywords[0] if keywords else name
            else:
                prompt_clauses[name] = str(keywords)
    else:
        prompt_analysis = {}
        # Fallback: dùng prompt_clauses mặc định
        prompt_clauses = {
            "view_parents": "parents should teach children",
            "view_school": "school is best place",
        }
        print("\n📋 [Bước 0] Bỏ qua phân tích đề (dùng mặc định)")

    # ========== BƯỚC 1: LUỒNG 1 (Deberta) ==========
    print("\n🔬 [Bước 1] Chạy Luồng 1 - Deberta...")
    flow1_result = run_flow1(essay_text, prompt_text)
    print(f"   ✅ Điểm Deberta: Overall = {flow1_result['ielts_scores']['Overall']}")

    # ========== BƯỚC 2: LUỒNG 2 (Heuristic) ==========
    print("\n🔬 [Bước 2] Chạy Luồng 2 - Heuristic...")
    flow2_result = run_flow2(
        essay_text=essay_text,
        prompt_clauses=prompt_clauses,
        prompt_text=prompt_text,
        main_topic=prompt_analysis.get("main_topic", ""),
        required_elements=prompt_analysis.get("required_elements", []),
        keywords=prompt_analysis.get("keywords", [])
    )
    print(f"   ✅ Lỗi grammar: {flow2_result['grammar_error_count']}")
    print(f"   ✅ Câu lệch tâm: {flow2_result['total_off_topic_sentences']}")

    # ========== BƯỚC 3: LUỒNG 3 (Gemini tổng hợp) ==========
    if use_gemini:
        print("\n🧠 [Bước 3] Gemini tổng hợp và ra quyết định...")
        final_decision = final_decision_with_gemini(
            essay_text=essay_text,
            prompt_text=prompt_text,
            luong1_scores=flow1_result["ielts_scores"],
            luong2_stats=flow2_result,
            prompt_analysis=prompt_analysis
        )
    else:
        # Không dùng Gemini: kết quả cuối cùng là Luồng 1
        final_decision = {
            "final_scores": flow1_result["ielts_scores"],
            "adjustment_reason": "Gemini disabled, using Luong 1 scores",
            "feedback_vietnamese": "Hệ thống chưa bật Gemini.",
            "confidence_percent": 70,
        }

    # ========== IN KẾT QUẢ ==========
    print("\n" + "=" * 60)
    print("🏆 KẾT QUẢ CUỐI CÙNG")
    print("=" * 60)

    print("\n📊 Điểm số chính thức:")
    for k, v in final_decision.get("final_scores", {}).items():
        print(f"   - {k}: {v}")

    print(f"\n📝 Điều chỉnh: {final_decision.get('adjustment_reason', 'Không')}")
    print(f"\n💬 Phản hồi: {final_decision.get('feedback_vietnamese', '')}")
    print(f"\n🎯 Độ tin cậy: {final_decision.get('confidence_percent', 0)}%")

    return {"flow1": flow1_result, "flow2": flow2_result, "final": final_decision}


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    # Chạy pipeline với dữ liệu mẫu
    results = run_full_pipeline(
        essay_text=SAMPLE_ESSAY,
        prompt_text=SAMPLE_PROMPT,
        use_gemini=True,  # Set False nếu không muốn dùng Gemini
    )

    # Đóng grammar tool
    close_grammar_tool()

    print("\n✅ Kết thúc pipeline!")
