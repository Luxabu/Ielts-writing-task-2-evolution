# ============================================================
# PROMPT TEMPLATES CHO GEMINI
# ============================================================

# BẢNG TIÊU CHÍ IELTS WRITING TASK 2 (BAND 0-9)
IELTS_BAND_DESCRIPTORS = """
TIÊU CHÍ IELTS WRITING TASK 2 (BAND 0-9):

BAND 9: Đáp ứng đầy đủ, ý tưởng sâu sắc, mở rộng. Liên kết mạch lạc, từ vựng đa dạng, ngữ pháp chính xác.
BAND 8: Đáp ứng đầy đủ, ý tưởng mở rộng. Tổ chức tốt, từ vựng linh hoạt, ít lỗi ngữ pháp.
BAND 7: Đáp ứng tất cả phần. Tổ chức rõ ràng, tiến triển logic. Từ vựng đa dạng, kiểm soát ngữ pháp tốt.
BAND 6: Đáp ứng nhưng chưa đầy đủ. Sắp xếp mạch lạc, từ vựng đủ dùng, lỗi ngữ pháp không ảnh hưởng.
BAND 5: Đáp ứng một phần. Thiếu tổ chức, từ vựng hạn chế, lỗi ngữ pháp thường xuyên.
BAND 4: Đáp ứng tối thiểu. Thiếu mạch lạc, từ vựng cơ bản, lỗi ngữ pháp làm méo ý.
BAND 3: Không đáp ứng yêu cầu. Ý tưởng lộn xộn, từ vựng rất hạn chế, lỗi sai ý.
BAND 2: Hầu như không đáp ứng. Không tổ chức, từ vựng cực kỳ hạn chế.
BAND 1: Hoàn toàn không liên quan. Không truyền tải được thông điệp.
BAND 0: Không làm bài.

CHI TIẾT THEO TIÊU CHÍ:
- Task Achievement: Mức độ đáp ứng yêu cầu đề bài (paraphrase, thesis, cover clauses, conclusion)
- Coherence & Cohesion: Tổ chức đoạn văn, liên kết ý, flow giữa các đoạn
- Vocabulary: Đa dạng từ vựng, CEFR level, paraphrase, từ học thuật
- Grammar: Độ chính xác, đa dạng cấu trúc, số lỗi
"""


def get_prompt_analysis_template(prompt_text: str) -> str:
    """Prompt phân tích đề bài IELTS - trả về JSON thuần túy đầy đủ các key"""
    return f"""
Bạn là chuyên gia phân tích đề thi IELTS Writing Task 2.

ĐỀ BÀI:
{prompt_text}

Hãy phân tích kỹ đề bài trên và trả về một JSON duy nhất có đầy đủ cấu trúc chính xác như sau:
{{
  "essay_type": "một trong các giá trị sau: agree_disagree, discuss_both_views, advantages_disadvantages, cause_solution, two_part_question",
  "main_topic": "chuỗi ngắn tóm tắt chủ đề chính của đề bài bằng tiếng Anh",
  "clauses": {{
    "ten_ve_1": ["cụm từ khóa 1 của vế 1", "cụm từ khóa 2 của vế 1"],
    "ten_ve_2": ["cụm từ khóa 3 của vế 2", "cụm từ khóa 4 của vế 2"]
  }},
  "required_elements": ["yêu cầu cụ thể 1 thí sinh cần làm", "yêu cầu cụ thể 2"],
  "keywords": ["từ khóa trọng tâm 1", "từ khóa trọng tâm 2", "từ khóa trọng tâm 3"]
}}

Quy tắc phân tách vế (clauses):
- discuss_both_views: view_1, view_2, opinion
- advantages_disadvantages: advantages, disadvantages
- cause_solution: causes, solutions
- agree_disagree: statement, my_position
- two_part_question: part_1, part_2

Mục required_elements và keywords dịch hoặc trích xuất hoàn toàn bằng tiếng Anh để phục vụ tính toán embedding.
Chỉ trả về chuỗi JSON thuần túy, tuyệt đối không viết thêm lời dẫn hay bọc trong ký tự markdown.
"""


def get_final_decision_template(
    essay_text: str, 
    prompt_text: str,
    luong1_scores: dict, 
    luong2_stats: dict,
    prompt_analysis: dict = None
) -> str:
    """Prompt tổng hợp - Gemini tự quyết định dựa trên số liệu thô"""
    
    if prompt_analysis is None:
        prompt_analysis = {}
    
    # Lấy dữ liệu từ intro_conc_analysis
    intro_conc = luong2_stats.get('intro_conc_analysis', {})
    intro = intro_conc.get('introduction', {})
    conc = intro_conc.get('conclusion', {})
    pair = intro_conc.get('pair_analysis', {})
    
    # Lấy dữ liệu từ body_analysis
    body_analysis = luong2_stats.get('body_analysis', [])
    
    # Lấy dữ liệu từ prompt_analysis
    essay_type = prompt_analysis.get('essay_type', 'unknown')
    clauses = prompt_analysis.get('clauses', {})
    
    # ==== TÓM TẮT BODY (thay vì body_text dài dòng) ====
    if body_analysis:
        avg_focus = sum(p.get('focus_score', 0) for p in body_analysis) / len(body_analysis)
        total_off_topic = luong2_stats.get('total_off_topic_sentences', 0)
        body_summary = f"""
- Số đoạn body: {len(body_analysis)}
- Focus score trung bình: {avg_focus:.2f}/1.0
- Tổng số câu lệch tâm: {total_off_topic}
"""
    else:
        body_summary = "❌ Không có body paragraphs"
    
    return f"""
Bạn là giám khảo IELTS chuyên nghiệp. Dưới đây là bảng tiêu chí chuẩn và dữ liệu phân tích khách quan.

{IELTS_BAND_DESCRIPTORS}

========================================
ĐỀ BÀI:
{prompt_text}

========================================
PHÂN TÍCH ĐỀ BÀI (TỪ GEMINI):
- Dạng bài: {essay_type}
- Các vế cần trả lời: {list(clauses.keys())}
- Chi tiết: {clauses}

========================================
BÀI LUẬN THÍ SINH:
{essay_text}

========================================
ĐIỂM THAM KHẢO TỪ MÔ HÌNH TRANSGAT:
- Task Achievement: {luong1_scores.get('Task Achievement', 'N/A')}
- Coherence & Cohesion: {luong1_scores.get('Coherence & Cohesion', 'N/A')}
- Vocabulary: {luong1_scores.get('Vocabulary', 'N/A')}
- Grammar: {luong1_scores.get('Grammar', 'N/A')}
- Overall: {luong1_scores.get('Overall', 'N/A')}

========================================
DỮ LIỆU THỐNG KÊ KHÁCH QUAN:

1. NGỮ PHÁP:
   Số lỗi ngữ pháp: {luong2_stats.get('grammar_error_count', 0)}
   (0-3: Xuất sắc, 4-7: Tốt, 8+: Cần cải thiện)

2. TỪ VỰNG (CEFR):
   Phân bố level: {luong2_stats.get('vocab_analysis', {}).get('level_counts', {})}
   CEFR trung bình: {luong2_stats.get('avg_cefr_level', 3.0)}/6.0
   Tổng từ nội dung: {luong2_stats.get('vocab_analysis', {}).get('total_content_words', 0)}

3. MỞ BÀI:
   Chất lượng: {intro.get('quality_score', 0):.2f}/1.0
   - Bám sát đề bài: {intro.get('similarity_to_prompt', 0):.0%}
   - Paraphrase tốt: {intro.get('paraphrase_score', 0):.0%}
   - Thesis statement: {'✅ Có' if intro.get('has_thesis', False) else '❌ Không'}
   - Độ dài: {intro.get('word_count', 0)} từ

4. KẾT BÀI:
   Chất lượng: {conc.get('quality_score', 0):.2f}/1.0
   - Bám sát đề bài: {conc.get('similarity_to_prompt', 0):.0%}
   - Tóm tắt ý: {'✅ Có' if conc.get('has_summary', False) else '❌ Không'}
   - Kết luận rõ ràng: {'✅ Có' if conc.get('has_conclusion_signal', False) else '❌ Không'}
   - Trả lời trực tiếp: {'✅ Có' if conc.get('has_direct_answer', False) else '❌ Không'}

5. SO SÁNH MỞ BÀI - KẾT BÀI:
   Điểm nhất quán: {pair.get('consistency_score', 0):.2f}/1.0
   - Tương đồng nội dung: {pair.get('similarity', 0):.0%}
   - Từ vựng trùng lặp: {pair.get('word_overlap', 0):.0%}
   - Quan điểm nhất quán: {'✅' if pair.get('opinion_consistent', False) else '❌'}

6. BODY PARAGRAPHS:
{body_summary}

7. BAO PHỦ ĐỀ BÀI (chi tiết từng vế):
   {luong2_stats.get('prompt_coverage', {})}

8. LIÊN KẾT GIỮA CÁC ĐOẠN:
   {luong2_stats.get('paragraph_flow_scores', [])}
   (0.7+: Tốt, 0.5-0.7: Trung bình, <0.5: Kém)

9. THỐNG KÊ TỔNG:
   Tổng từ: {luong2_stats.get('total_words', 0)}
   Tổng câu: {luong2_stats.get('total_sentences', 0)}
   Câu trung bình: {luong2_stats.get('avg_sentence_length', 0)} từ/câu

========================================
YÊU CẦU ĐÁNH GIÁ:

Hãy chấm điểm từng tiêu chí (0-9, có thể .5) dựa trên dữ liệu trên.

Tính Overall = (4 tiêu chí)/4, làm tròn theo quy tắc IELTS (.25->.5, .75->1.0)

========================================
TRẢ VỀ JSON DUY NHẤT:

{{
  "final_scores": {{
    "Task Achievement": float,
    "Coherence & Cohesion": float,
    "Vocabulary": float,
    "Grammar": float,
    "Overall": float
  }},
  "adjustment_reason": "string (lý do điều chỉnh so với TransGAT, hoặc 'TransGAT phù hợp')",
  "feedback_vietnamese": "string (phản hồi chi tiết bằng tiếng Việt, 150-200 từ)",
  "confidence_percent": int (0-100, thể hiện độ tin cậy của đánh giá)
}}
"""