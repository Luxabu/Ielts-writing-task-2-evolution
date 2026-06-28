def round_band_score(score):
    """Làm tròn điểm IELTS theo quy tắc chuẩn"""
    if score < 0:
        return 0.0
    if score > 9:
        return 9.0
    integer_part = int(score)
    decimal_part = score - integer_part
    if decimal_part < 0.25:
        return float(integer_part)
    elif decimal_part < 0.75:
        return integer_part + 0.5
    else:
        return integer_part + 1.0


def calculate_ielts_scores(task, coherence, vocab, grammar):
    """Tính điểm IELTS chuẩn từ 4 tiêu chí thành phần"""
    rounded_scores = {
        "Task Achievement": round_band_score(task),
        "Coherence & Cohesion": round_band_score(coherence),
        "Vocabulary": round_band_score(vocab),
        "Grammar": round_band_score(grammar),
    }
    raw_overall = sum(rounded_scores.values()) / 4
    rounded_scores["Overall"] = round_band_score(raw_overall)
    return rounded_scores
