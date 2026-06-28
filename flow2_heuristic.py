# ============================================================
# LUỒNG 2: HEURISTIC - GRAMMAR, CEFR, EMBEDDING, STRUCTURE
# ============================================================

import language_tool_python
from cefrpy import CEFRSpaCyAnalyzer
import spacy
import torch
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer
from config import EXCLUDED_POS, ENTITY_TYPES_TO_SKIP, OFF_TOPIC_THRESHOLD, PROMPT_COVERAGE_THRESHOLD

# Khởi tạo các công cụ (global)
print("⏳ [Luồng 2] Đang khởi tạo công cụ...")

grammar_tool = language_tool_python.LanguageTool('en-US')
nlp = spacy.load("en_core_web_sm")
cefr_analyzer = CEFRSpaCyAnalyzer(entity_types_to_skip=ENTITY_TYPES_TO_SKIP)

# Sentence embedding model
st_tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
st_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
st_model.eval()

print("✅ [Luồng 2] Công cụ đã sẵn sàng")


# ============================================================
# HÀM TRỢ GIÚP
# ============================================================

def get_sentence_embedding(texts):
    """Trích xuất vector embedding"""
    if isinstance(texts, str):
        texts = [texts]
    inputs = st_tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = st_model(**inputs)
    attention_mask = inputs['attention_mask']
    token_embeddings = outputs[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return (sum_embeddings / sum_mask).numpy()


def analyze_vocabulary_cefr(essay_text, doc=None):
    """Phân tích từ vựng CEFR"""
    if doc is None:
        doc = nlp(essay_text)
    all_tokens = cefr_analyzer.analyze_doc(doc)
    
    filtered_tokens = []
    for token in all_tokens:
        try:
            if hasattr(token, '__getitem__'):
                word = token[0] if len(token) > 0 else None
                pos = token[1] if len(token) > 1 else None
                is_entity = token[2] if len(token) > 2 else False
                level = token[3] if len(token) > 3 else None
            else:
                word = getattr(token, 'word', None)
                pos = getattr(token, 'pos', None)
                is_entity = getattr(token, 'is_entity', False)
                level = getattr(token, 'level', None)
            
            if not word or not pos:
                continue

            pos_clean = pos.strip()
            if word.lower() in ['is', 'am', 'are', 'was', 'were', 'been', 'has', 'have', 'had', 'do', 'does', 'did']:
                continue
            
            if pos_clean not in EXCLUDED_POS and not is_entity:
                if level:
                    filtered_tokens.append({'word': word, 'pos': pos_clean, 'level': level})
        except Exception:
            continue
            
    level_counts = {'A1': 0, 'A2': 0, 'B1': 0, 'B2': 0, 'C1': 0, 'C2': 0}
    words_by_level = {'A1': [], 'A2': [], 'B1': [], 'B2': [], 'C1': [], 'C2': []}
    level_map = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
    
    for token in filtered_tokens:
        level_value = token['level']
        if level_value and 1.0 <= level_value <= 6.0:
            level_idx = int(round(level_value)) - 1
            if 0 <= level_idx < 6:
                level_name = level_map[level_idx]
                level_counts[level_name] += 1
                words_by_level[level_name].append(token['word'].lower())
    
    return {
        'level_counts': level_counts,
        'words_by_level': words_by_level,
        'total_content_words': sum(level_counts.values())
    }


def analyze_sentence_focus(sentences, topic_sentence=None):
    """
    Đo độ tập trung của các câu trong đoạn
    
    Args:
        sentences: List các câu trong đoạn
        topic_sentence: Câu chủ đề (nếu có). Nếu None, dùng câu đầu tiên.
    """
    if len(sentences) < 2:
        return {
            "potential_off_topic_count": 0, 
            "paragraph_focus_score": 1.0,
            "sentence_similarities": []
        }
    
    # Nếu không có topic_sentence, lấy câu đầu làm topic
    if topic_sentence is None:
        topic_sentence = sentences[0]
    
    topic_embedding = get_sentence_embedding([topic_sentence])[0]
    sentence_embeddings = get_sentence_embedding(sentences)
    
    off_topic_count = 0
    sentence_similarities = []
    
    for i, sent_emb in enumerate(sentence_embeddings):
        # Bỏ qua chính topic sentence
        if i == 0 and topic_sentence == sentences[0]:
            sentence_similarities.append(1.0)
            continue
            
        sim_to_topic = cosine_similarity([sent_emb], [topic_embedding])[0][0]
        sentence_similarities.append(float(round(sim_to_topic, 3)))
        
        if sim_to_topic < OFF_TOPIC_THRESHOLD:
            off_topic_count += 1
    
    # Tính focus score: tỷ lệ câu không lạc đề
    total_sentences = len(sentences) - 1  # Trừ topic sentence
    if total_sentences == 0:
        focus_score = 1.0
    else:
        focus_score = 1.0 - (off_topic_count / total_sentences)
    
    return {
        "potential_off_topic_count": off_topic_count,
        "paragraph_focus_score": float(round(focus_score, 2)),
        "sentence_similarities": sentence_similarities
    }


def analyze_paragraph_flow(paragraphs, topic_sentences):
    """
    Tính độ trôi chảy giữa các đoạn dựa trên topic sentences
    """
    if len(topic_sentences) < 2:
        return []
    
    embeddings = get_sentence_embedding(topic_sentences)
    scores = []
    for i in range(len(embeddings) - 1):
        sim = cosine_similarity([embeddings[i]], [embeddings[i+1]])[0][0]
        scores.append(float(round(sim, 2)))
    return scores


def check_prompt_coverage(prompt_clauses, paragraphs, topic_sentences):
    if not paragraphs or not topic_sentences:
        return {}
    
    para_embeddings = get_sentence_embedding(topic_sentences)
    coverage_report = {}
    
    for clause_name, clause_text in prompt_clauses.items():
        # ==== ĐOẠN VÁ: Ép kiểu từ list về chuỗi để bảo vệ Tokenizer ====
        if isinstance(clause_text, list):
            clause_text = clause_text[0] if clause_text else clause_name
        else:
            clause_text = str(clause_text)
        # ============================================================
        
        clause_emb = get_sentence_embedding([clause_text])[0]
        similarities = [cosine_similarity([para_emb], [clause_emb])[0][0] for para_emb in para_embeddings]
        active_paragraphs = sum(1 for score in similarities if score > PROMPT_COVERAGE_THRESHOLD)
        
        coverage_report[clause_name] = {
            "similarity_per_para": [float(round(s, 2)) for s in similarities],
            "mentioned_in_paragraphs_count": active_paragraphs,       
            "max_similarity": float(round(max(similarities), 2)) if similarities else 0
        }
    return coverage_report


# ============================================================
# PHÂN TÍCH BODY PARAGRAPHS (2 CẤP ĐỘ)
# ============================================================

def analyze_body_paragraphs(paragraphs, body_indices, prompt_clauses):
    results = []
    
    for idx in body_indices:
        para = paragraphs[idx]
        para_doc = nlp(para)
        para_sentences = [s.text.strip() for s in para_doc.sents if len(s.text.strip()) > 5]
        
        if not para_sentences:
            para_sentences = [para[:200]]
        
        topic_sent = para_sentences[0]
        topic_embedding = get_sentence_embedding([topic_sent])[0]
        
        para_embeddings = get_sentence_embedding(para_sentences)
        para_centroid = np.mean(para_embeddings, axis=0)
        
        clause_scores = {}
        for clause_name, clause_texts in prompt_clauses.items():
            # ==== SỬA: clause_texts là LIST, lấy phần tử đầu tiên ====
            if isinstance(clause_texts, list):
                clause_text = clause_texts[0] if clause_texts else clause_name
            else:
                clause_text = clause_texts
            
            clause_emb = get_sentence_embedding([clause_text])[0]
            
            topic_sim = cosine_similarity([topic_embedding], [clause_emb])[0][0]
            para_sim = cosine_similarity([para_centroid], [clause_emb])[0][0]
            combined_score = topic_sim * 0.6 + para_sim * 0.4
            
            clause_scores[clause_name] = {
                'topic_sentence_similarity': round(topic_sim, 2),
                'paragraph_centroid_similarity': round(para_sim, 2),
                'combined_score': round(combined_score, 2),
                'is_covered': combined_score > PROMPT_COVERAGE_THRESHOLD
            }
        
        best_clause = max(clause_scores.items(), key=lambda x: x[1]['combined_score'])
        focus_result = analyze_sentence_focus(para_sentences, topic_sent)
        
        results.append({
            'para_index': idx + 1,
            'topic_sentence': topic_sent[:150] + "..." if len(topic_sent) > 150 else topic_sent,
            'topic_sentence_full': topic_sent,
            'best_matching_clause': best_clause[0],
            'best_match_score': best_clause[1]['combined_score'],
            'clause_scores': clause_scores,
            'focus_score': focus_result['paragraph_focus_score'],
            'off_topic_count': focus_result['potential_off_topic_count'],
            'sentence_count': len(para_sentences),
            'word_count': len(para.split())
        })
    
    return results


# ============================================================
# PHÂN TÍCH MỞ BÀI VÀ KẾT BÀI
# ============================================================

def analyze_intro_conclusion_pair(intro_text, conc_text, prompt_text):
    """
    Phân tích mở bài và kết bài:
    1. So sánh với nhau (nội dung phải tương đồng)
    2. So với đề bài (có bám sát không)
    """
    results = {
        'introduction': {},
        'conclusion': {},
        'pair_analysis': {}
    }
    
    if not intro_text:
        results['introduction'] = {
            'has_introduction': False,
            'quality_score': 0,
            'feedback': '❌ Không có mở bài'
        }
    
    if not conc_text:
        results['conclusion'] = {
            'has_conclusion': False,
            'quality_score': 0,
            'feedback': '❌ Không có kết bài'
        }
    
    if not intro_text or not conc_text:
        return results
    
    # ==== EMBEDDING ====
    intro_embedding = get_sentence_embedding([intro_text])[0]
    conc_embedding = get_sentence_embedding([conc_text])[0]
    prompt_embedding = get_sentence_embedding([prompt_text])[0]
    
    # ==== 1. SO SÁNH MỞ BÀI VỚI KẾT BÀI ====
    intro_conc_similarity = cosine_similarity([intro_embedding], [conc_embedding])[0][0]
    
    # Phân tích từ vựng: mở bài và kết bài dùng từ khác hay giống nhau?
    intro_words = set(intro_text.lower().split())
    conc_words = set(conc_text.lower().split())
    word_overlap = len(intro_words.intersection(conc_words)) / max(1, len(intro_words))
    
    # Kiểm tra quan điểm có nhất quán không
    opinion_words = ['agree', 'disagree', 'believe', 'think', 'opinion', 'view', 'assert', 'contend']
    intro_opinion = any(word in intro_text.lower() for word in opinion_words)
    conc_opinion = any(word in conc_text.lower() for word in opinion_words)
    opinion_consistent = intro_opinion == conc_opinion
    
    # Điểm nhất quán
    consistency_score = round(
        intro_conc_similarity * 0.4 +
        word_overlap * 0.3 +
        (1.0 if opinion_consistent else 0) * 0.3,
        2
    )
    
    results['pair_analysis'] = {
        'similarity': round(intro_conc_similarity, 2),
        'word_overlap': round(word_overlap, 2),
        'opinion_consistent': opinion_consistent,
        'consistency_score': consistency_score,
        'feedback': f"""
- Độ tương đồng nội dung: {intro_conc_similarity:.0%}
- Từ vựng trùng lặp: {word_overlap:.0%}
- Quan điểm nhất quán: {'✅' if opinion_consistent else '❌'}
- Điểm nhất quán tổng thể: {consistency_score:.2f}/1.0
        """
    }
    
    # ==== 2. SO SÁNH MỞ BÀI VỚI ĐỀ BÀI ====
    intro_prompt_sim = cosine_similarity([intro_embedding], [prompt_embedding])[0][0]
    
    # Paraphrase: đo sự khác biệt từ vựng
    prompt_words = set(prompt_text.lower().split())
    intro_words_set = set(intro_text.lower().split())
    prompt_overlap = len(prompt_words.intersection(intro_words_set)) / max(1, len(prompt_words))
    paraphrase_score = 1.0 - prompt_overlap
    
    # Có thesis không?
    has_thesis = any(word in intro_text.lower() for word in 
                    ['believe', 'think', 'agree', 'disagree', 'opinion', 'view', 'assert', 'contend', 'argue'])
    
    # Độ dài hợp lý
    intro_word_count = len(intro_text.split())
    if 30 <= intro_word_count <= 80:
        length_score = 1.0
    elif 20 <= intro_word_count < 30 or 80 < intro_word_count <= 120:
        length_score = 0.7
    else:
        length_score = 0.4
    
    intro_quality = round(
        intro_prompt_sim * 0.25 +
        paraphrase_score * 0.30 +
        (1.0 if has_thesis else 0) * 0.25 +
        length_score * 0.20,
        2
    )
    
    results['introduction'] = {
        'has_introduction': True,
        'similarity_to_prompt': round(intro_prompt_sim, 2),
        'paraphrase_score': round(paraphrase_score, 2),
        'word_overlap_with_prompt': round(prompt_overlap, 2),
        'has_thesis': has_thesis,
        'word_count': intro_word_count,
        'length_score': length_score,
        'quality_score': intro_quality,
        'feedback': f"""
- Bám sát đề bài: {intro_prompt_sim:.0%}
- Paraphrase tốt: {paraphrase_score:.0%} từ vựng khác biệt
- Thesis statement: {'✅ Có' if has_thesis else '❌ Không có'}
- Độ dài: {intro_word_count} từ {'✅' if 30 <= intro_word_count <= 80 else '⚠️'}
- Điểm chất lượng: {intro_quality:.2f}/1.0
        """
    }
    
    # ==== 3. SO SÁNH KẾT BÀI VỚI ĐỀ BÀI ====
    conc_prompt_sim = cosine_similarity([conc_embedding], [prompt_embedding])[0][0]
    
    # Có tóm tắt không?
    has_summary = any(word in conc_text.lower() for word in 
                     ['summary', 'summarize', 'overall', 'in short', 'to sum up', 'in brief'])
    
    # Có kết luận rõ ràng không?
    has_conclusion_signal = any(word in conc_text.lower() for word in 
                               ['conclude', 'conclusion', 'finally', 'ultimately', 'in the end'])
    
    # Có trả lời trực tiếp không?
    has_direct_answer = any(word in conc_text.lower() for word in 
                           ['agree', 'disagree', 'believe', 'think', 'opinion'])
    
    # Có đề xuất/dự đoán không?
    has_recommendation = any(word in conc_text.lower() for word in 
                            ['should', 'need to', 'must', 'will', 'would', 'could', 'future'])
    
    # Độ dài hợp lý
    conc_word_count = len(conc_text.split())
    if 20 <= conc_word_count <= 60:
        conc_length_score = 1.0
    elif 10 <= conc_word_count < 20 or 60 < conc_word_count <= 90:
        conc_length_score = 0.7
    else:
        conc_length_score = 0.4
    
    conc_quality = round(
        conc_prompt_sim * 0.20 +
        (1.0 if has_summary else 0) * 0.20 +
        (1.0 if has_conclusion_signal else 0) * 0.20 +
        (1.0 if has_direct_answer else 0) * 0.20 +
        conc_length_score * 0.20,
        2
    )
    
    results['conclusion'] = {
        'has_conclusion': True,
        'similarity_to_prompt': round(conc_prompt_sim, 2),
        'has_summary': has_summary,
        'has_conclusion_signal': has_conclusion_signal,
        'has_direct_answer': has_direct_answer,
        'has_recommendation': has_recommendation,
        'word_count': conc_word_count,
        'length_score': conc_length_score,
        'quality_score': conc_quality,
        'feedback': f"""
- Bám sát đề bài: {conc_prompt_sim:.0%}
- Tóm tắt ý: {'✅ Có' if has_summary else '❌ Không có'}
- Dấu hiệu kết luận: {'✅ Có' if has_conclusion_signal else '❌ Không có'}
- Trả lời trực tiếp: {'✅ Có' if has_direct_answer else '❌ Không có'}
- Đề xuất/dự đoán: {'✅ Có' if has_recommendation else '❌ Không có'}
- Điểm chất lượng: {conc_quality:.2f}/1.0
        """
    }
    
    return results


# ============================================================
# HÀM CHÍNH CỦA LUỒNG 2
# ============================================================

def run_flow2(
    essay_text: str, 
    prompt_clauses: dict, 
    prompt_text: str = "",
    main_topic: str = "",
    required_elements: list = None,
    keywords: list = None
) -> dict:
    """
    Chạy Luồng 2: Trả về các chỉ số thống kê
    
    Args:
        essay_text: Bài luận của thí sinh
        prompt_clauses: Các vế của đề bài (từ Gemini)
        prompt_text: Đề bài gốc
        main_topic: Chủ đề chính (từ Gemini)
        required_elements: Các yêu cầu cần đáp ứng (từ Gemini)
        keywords: Từ khóa quan trọng (từ Gemini)
    """
    if required_elements is None:
        required_elements = []
    if keywords is None:
        keywords = []
    
    print("   [Luồng 2] Đang phân tích...")
    doc = nlp(essay_text)
    paragraphs = [p.strip() for p in essay_text.split('\n') if len(p.strip()) > 10]
    
    if not paragraphs:
        paragraphs = [essay_text]
    
    # ============================================================
    # 1. NGỮ PHÁP
    # ============================================================
    matches = grammar_tool.check(essay_text)
    entity_offsets = [(ent.start_char, ent.end_char) for ent in doc.ents if ent.label_ in ENTITY_TYPES_TO_SKIP]
    
    grammar_error_count = 0
    grammar_error_details = []
    
    for match in matches:
        # Bỏ qua lỗi trong entity
        if any(start <= match.offset <= end for start, end in entity_offsets):
            continue
        
        # Bỏ qua lỗi chính tả tên riêng
        if "spelling" in match.rule_id and len(match.replacements) > 0 and match.replacements[0][0].isupper():
            continue
        
        grammar_error_count += 1
        grammar_error_details.append({
            'message': match.message,
            'replacements': match.replacements[:3] if match.replacements else []
        })
    
    # ============================================================
    # 2. TỪ VỰNG CEFR
    # ============================================================
    vocab_analysis = analyze_vocabulary_cefr(essay_text, doc=doc)
    
    # ============================================================\n",
    # 3. PHÂN LOẠI ĐOẠN VĂN (Đã cải tiến logic)\n",
    # ============================================================\n",
    num_paragraphs = len(paragraphs)
    is_intro = [False] * num_paragraphs
    is_conclusion = [False] * num_paragraphs
    body_indices = []
    
    for idx, para in enumerate(paragraphs):
        para_lower = para.lower()
        
        # Chỉ coi là Intro nếu là đoạn ĐẦU TIÊN
        if idx == 0:
            is_intro[idx] = True
        
        # Chỉ coi là Conclusion nếu là đoạn CUỐI CÙNG hoặc đoạn kế cuối có từ khóa mạnh
        elif idx == num_paragraphs - 1 or (idx > 1 and any(word in para_lower for word in ['in conclusion', 'to sum up', 'conclude'])):
            is_conclusion[idx] = True
            
        # Các đoạn ở giữa chắc chắn là Body
        else:
            body_indices.append(idx)
            
    # Phòng thủ: Nếu phân loại xong mà body rỗng do bài viết quá ngắn
    if not body_indices:
        for idx in range(num_paragraphs):
            if not is_intro[idx] and not is_conclusion[idx]:
                body_indices.append(idx)
    
    # ============================================================
    # 4. PHÂN TÍCH BODY PARAGRAPHS (2 CẤP ĐỘ)
    # ============================================================
    body_analysis = analyze_body_paragraphs(paragraphs, body_indices, prompt_clauses)
    
    total_off_topic_found = sum(p['off_topic_count'] for p in body_analysis)
    body_topic_sentences = [p['topic_sentence_full'] for p in body_analysis]
    body_texts = [paragraphs[i] for i in body_indices]
    
    # ============================================================
    # 5. FLOW GIỮA CÁC BODY PARAGRAPHS
    # ============================================================
    paragraph_flow_scores = analyze_paragraph_flow(body_texts, body_topic_sentences)
    
    # ============================================================
    # 6. BAO PHỦ ĐỀ BÀI (TỪ BODY)
    # ============================================================
    if body_topic_sentences and prompt_clauses:
        prompt_coverage = check_prompt_coverage(
            prompt_clauses, 
            body_texts,
            body_topic_sentences
        )
    else:
        prompt_coverage = {}
    
    # ============================================================
    # 7. PHÂN TÍCH MỞ BÀI VÀ KẾT BÀI
    # ============================================================
    intro_indices = [i for i, v in enumerate(is_intro) if v]
    conclusion_indices = [i for i, v in enumerate(is_conclusion) if v]
    
    intro_text = ' '.join([paragraphs[i] for i in intro_indices]) if intro_indices else ""
    conc_text = ' '.join([paragraphs[i] for i in conclusion_indices]) if conclusion_indices else ""
    
    # ==== PHÂN TÍCH CẶP MỞ BÀI - KẾT BÀI ====
    intro_conc_analysis = analyze_intro_conclusion_pair(intro_text, conc_text, prompt_text)
    
    # ============================================================
    # 8. KEYWORD USAGE (nếu có)
    # ============================================================
    keyword_usage = {}
    if keywords:
        for kw in keywords:
            count = essay_text.lower().count(kw.lower())
            keyword_usage[kw] = count
    
    # ============================================================
    # 9. REQUIREMENT COVERAGE (nếu có)
    # ============================================================
    requirement_coverage = {}
    if required_elements and body_topic_sentences:
        for req in required_elements:
            req_embedding = get_sentence_embedding([req])[0]
            req_covered = False
            max_sim = 0
            
            for topic_sent in body_topic_sentences:
                topic_emb = get_sentence_embedding([topic_sent])[0]
                sim = cosine_similarity([topic_emb], [req_embedding])[0][0]
                if sim > max_sim:
                    max_sim = sim
                if sim > PROMPT_COVERAGE_THRESHOLD:
                    req_covered = True
                    break
            
            requirement_coverage[req] = {
                'covered': req_covered,
                'max_similarity': round(max_sim, 2)
            }
    
    # ============================================================
    # 10. THỐNG KÊ TỔNG HỢP
    # ============================================================
    total_words = len(essay_text.split())
    total_sentences = len([sent for sent in doc.sents])
    avg_sentence_length = total_words / max(1, total_sentences)
    
    # Tính CEFR trung bình
    level_weights = {'A1': 1, 'A2': 2, 'B1': 3, 'B2': 4, 'C1': 5, 'C2': 6}
    weighted_sum = 0
    total_leveled_words = 0
    for level, count in vocab_analysis['level_counts'].items():
        weighted_sum += level_weights[level] * count
        total_leveled_words += count
    avg_cefr_level = weighted_sum / max(1, total_leveled_words) if total_leveled_words > 0 else 3.0
    
    return {
        # Ngữ pháp
        'grammar_error_count': grammar_error_count,
        'grammar_error_details': grammar_error_details[:20],
        
        # Từ vựng
        'vocab_analysis': vocab_analysis,
        'avg_cefr_level': round(avg_cefr_level, 2),
        
        # Body analysis (2 cấp độ)
        'body_analysis': body_analysis,
        'total_off_topic_sentences': total_off_topic_found,
        'paragraph_flow_scores': paragraph_flow_scores,
        'prompt_coverage': prompt_coverage,
        'body_paragraph_count': len(body_indices),
        
        # Mở bài & Kết bài (so sánh lẫn nhau + so với đề)
        'intro_conc_analysis': intro_conc_analysis,
        
        # Keyword và requirement
        'keyword_usage': keyword_usage,
        'requirement_coverage': requirement_coverage,
        'main_topic': main_topic,
        'required_elements': required_elements,
        'keywords': keywords,
        
        # Thống kê tổng
        'total_words': total_words,
        'total_sentences': total_sentences,
        'avg_sentence_length': round(avg_sentence_length, 1),
        
        # Phân loại
        'paragraph_types': {
            'intro': [i+1 for i in intro_indices],
            'body': [i+1 for i in body_indices],
            'conclusion': [i+1 for i in conclusion_indices]
        }
    }


def close_grammar_tool():
    """Đóng grammar tool"""
    grammar_tool.close()