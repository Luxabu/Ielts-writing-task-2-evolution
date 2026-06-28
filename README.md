# 🏆 Hệ thống Chấm Điểm IELTS Writing Task 2 (Hybrid Approach)

Hệ thống chấm điểm bài luận IELTS Writing Task 2 kết hợp giữa mô hình học sâu (Deep Learning), các thuật toán phân tích ngôn ngữ tự nhiên (NLP Heuristics) và mô hình ngôn ngữ lớn (Large Language Models - Gemini) để đưa ra điểm số chính xác và nhận xét chi tiết nhất cho người học.

---

## 📌 Tổng quan Kiến trúc Hệ thống

Hệ thống được thiết kế theo mô hình **Hybrid Pipeline 3 Luồng** (3-Flow Architecture):

```mermaid
graph TD
    A[Input: Đề bài & Bài luận] --> B[Bước 0: Phân tích đề bài - Gemini API]
    B -->|Các vế, Chủ đề, Từ khóa| C[Luồng 2: Phân tích Heuristics - NLP]
    A --> D[Luồng 1: Chấm điểm Deep Learning - DeBERTa]
    C -->|Dữ liệu thống kê khách quan| E[Luồng 3: Tổng hợp & Ra quyết định - Gemini API]
    D -->|Điểm số dự đoán ban đầu| E
    E --> F[Output: Điểm số chính thức & Feedback tiếng Việt chi tiết]
```

### 1. Luồng 1: Deep Learning Scoring ([flow1_deberta.py](file:///d:/05-06_HK2/nlp/Hybrid/flow1_deberta.py))
*   **Mô hình**: Sử dụng mô hình Sequence Classification dựa trên kiến trúc **DeBERTa** được lưu trữ cục bộ tại thư mục [deberta](file:///d:/05-06_HK2/nlp/Hybrid/deberta).
*   **Cách hoạt động**: 
    *   Đầu vào là sự kết hợp giữa Đề bài (Prompt) và Bài luận (Essay).
    *   Mô hình thực hiện hồi quy (regression) dự đoán đồng thời điểm số cho 4 tiêu chí chấm điểm IELTS chính thức:
        1.  **Task Achievement (TA)**
        2.  **Coherence & Cohesion (CC)**
        3.  **Lexical Resource (LR)**
        4.  **Grammatical Range & Accuracy (GRA)**
    *   Các điểm số đầu ra được giới hạn trong khoảng từ 0.0 đến 9.0.

### 2. Luồng 2: Phân tích Heuristic & Đo lường Ngữ nghĩa ([flow2_heuristic.py](file:///d:/05-06_HK2/nlp/Hybrid/flow2_heuristic.py))
Luồng này thực hiện tính toán một cách khách quan các chỉ số ngôn ngữ và cấu trúc bài viết thông qua các công cụ NLP truyền thống và mô hình Sentence Embeddings:
*   **Phân tích Ngữ pháp (Grammar)**:
    *   Sử dụng `language_tool_python` để phát hiện và đếm số lỗi ngữ pháp, lỗi chính tả.
    *   Hệ thống có bộ lọc thông minh sử dụng thực thể tên riêng và từ loại (`SpaCy` POS tagging) nhằm loại bỏ các lỗi chính tả không đáng có (như tên riêng quốc gia, tên người, địa danh).
*   **Đo lường Từ vựng (CEFR)**:
    *   Sử dụng thư viện `cefrpy` và bộ parser của `SpaCy` để gán nhãn cấp độ từ vựng theo khung tham chiếu châu Âu (CEFR: từ A1 đến C2).
    *   Đưa ra thống kê phân phối cấp độ từ vựng trong bài và tính toán điểm **CEFR trung bình** của toàn bài viết.
*   **Tính toán độ Mạch lạc & Sự tập trung (Sentence Embeddings - MiniLM)**:
    *   Sử dụng mô hình `sentence-transformers/all-MiniLM-L6-v2` để chuyển đổi các câu văn thành các vector đặc trưng (embeddings).
    *   **Paragraph Focus (Độ tập trung của đoạn)**: Tính độ tương đồng ngữ nghĩa (Cosine Similarity) giữa các câu con trong đoạn văn so với câu chủ đề (Topic Sentence - thường là câu đầu tiên). Giúp phát hiện các câu bị lệch đề (Off-topic).
    *   **Paragraph Flow (Mạch liên kết giữa các đoạn)**: Đo độ tương quan ngữ nghĩa giữa các câu chủ đề của các đoạn thân bài kế cận.
    *   **Prompt Coverage (Độ bao phủ đề bài)**: Đo độ tương đồng ngữ nghĩa giữa các đoạn thân bài với từng vế điều kiện được trích xuất từ đề bài.
*   **Đánh giá Mở bài & Kết bài (Intro & Conclusion Analysis)**:
    *   **Mở bài**: Đánh giá độ dài, khả năng paraphrase đề bài (dựa trên mức độ trùng lặp từ vựng thấp nhưng tương đồng ngữ nghĩa cao) và phát hiện sự tồn tại của Thesis Statement.
    *   **Kết bài**: Đánh giá sự hiện diện của các từ khóa báo hiệu kết luận (như *in conclusion, to sum up*), sự tóm tắt ý chính và đề xuất/dự đoán tương lai.
    *   **Tính Nhất quán (Intro-Conclusion Consistency)**: Đo độ tương đồng về quan điểm và ý nghĩa giữa Mở bài và Kết bài nhằm đảm bảo tính thống nhất lập luận xuyên suốt bài viết.

### 3. Luồng 3: Tổng hợp và Quyết định bởi LLM ([flow3_gemini.py](file:///d:/05-06_HK2/nlp/Hybrid/flow3_gemini.py))
Mô hình ngôn ngữ lớn **Gemini-2.5-Flash** đóng vai trò là "Giám khảo đầu não":
*   **Bước 0**: Phân tích đề bài để xác định dạng bài (Agree/Disagree, Discuss both views, Advantages/Disadvantages, v.v.), chủ đề chính, các vế cần thảo luận và các từ khóa quan trọng.
*   **Bước Cuối**: Thu nhận toàn bộ kết quả điểm số tham khảo từ **DeBERTa (Luồng 1)** và toàn bộ báo cáo phân tích số liệu khách quan từ **Heuristics (Luồng 2)**. Gemini sẽ tổng hợp thông tin, đưa ra điểm số đánh giá cuối cùng (có quyền điều chỉnh điểm số từ DeBERTa dựa trên bằng chứng lỗi ngữ pháp/CEFR từ Luồng 2) và viết nhận xét chi tiết bằng tiếng Việt.

---

## 📁 Cấu trúc Thư mục Dự án

*   [deberta/](file:///d:/05-06_HK2/nlp/Hybrid/deberta) - Chứa trọng số và cấu hình mô hình DeBERTa fine-tuned.
*   [data/](file:///d:/05-06_HK2/nlp/Hybrid/data)
    *   [ielts_writing_dataset_task2.csv](file:///d:/05-06_HK2/nlp/Hybrid/data/ielts_writing_dataset_task2.csv) - Tập dữ liệu IELTS gốc.
    *   [ielts_writing_dataset_task2_predicted.csv](file:///d:/05-06_HK2/nlp/Hybrid/data/ielts_writing_dataset_task2_predicted.csv) - Tập dữ liệu đầu ra chứa kết quả chấm điểm.
    *   [samples.py](file:///d:/05-06_HK2/nlp/Hybrid/data/samples.py) - Chứa đề bài và bài luận mẫu Band 6.5 để test nhanh.
*   [utils/](file:///d:/05-06_HK2/nlp/Hybrid/utils)
    *   [helpers.py](file:///d:/05-06_HK2/nlp/Hybrid/utils/helpers.py) - Các hàm phụ trợ (Quy tắc làm tròn điểm IELTS).
*   [app.py](file:///d:/05-06_HK2/nlp/Hybrid/app.py) - 🖥️ Giao diện Web UI (sử dụng Gradio).
*   [config.py](file:///d:/05-06_HK2/nlp/Hybrid/config.py) - ⚙️ File cấu hình hệ thống (API key, threshold similarity).
*   [flow1_deberta.py](file:///d:/05-06_HK2/nlp/Hybrid/flow1_deberta.py) - 🔬 Code thực thi Luồng 1 (Deep Learning).
*   [flow2_heuristic.py](file:///d:/05-06_HK2/nlp/Hybrid/flow2_heuristic.py) - 🔬 Code thực thi Luồng 2 (NLP Heuristics & Sentence Transformer).
*   [flow3_gemini.py](file:///d:/05-06_HK2/nlp/Hybrid/flow3_gemini.py) - 🔬 Code tương tác API Gemini (Phân tích & Tổng hợp).
*   [main.py](file:///d:/05-06_HK2/nlp/Hybrid/main.py) - 🚀 Điểm khởi chạy pipeline tích hợp.
*   [prompts.py](file:///d:/05-06_HK2/nlp/Hybrid/prompts.py) - 📝 Các mẫu System & User Prompt cho Gemini.
*   [requirements.txt](file:///d:/05-06_HK2/nlp/Hybrid/requirements.txt) - 📦 Các thư viện dependency của dự án.

---

## 🧮 Quy tắc Tính và Làm Tròn Điểm

Điểm số tổng thể (Overall Band Score) được tính dựa trên trung bình cộng của 4 tiêu chí thành phần và được làm tròn theo quy tắc chuẩn của kỳ thi IELTS:
*   Nếu phần thập phân $< 0.25$ $\rightarrow$ Làm tròn xuống số nguyên gần nhất (Ví dụ: $6.125 \rightarrow 6.0$).
*   Nếu $0.25 \le$ phần thập phân $< 0.75$ $\rightarrow$ Làm tròn thành $.5$ (Ví dụ: $6.25 \rightarrow 6.5$ hoặc $6.6 \rightarrow 6.5$).
*   Nếu phần thập phân $\ge 0.75$ $\rightarrow$ Làm tròn lên số nguyên tiếp theo (Ví dụ: $6.75 \rightarrow 7.0$ hoặc $6.875 \rightarrow 7.0$).

Quy tắc này được định nghĩa tại hàm `round_band_score` trong file [helpers.py](file:///d:/05-06_HK2/nlp/Hybrid/utils/helpers.py).

---

## 🛠️ Hướng dẫn Cài đặt & Sử dụng

### 1. Cài đặt môi trường
Đảm bảo bạn đã cài đặt Python (phiên bản khuyến nghị $\ge 3.9$). Cài đặt các thư viện cần thiết bằng lệnh:

```bash
pip install -r requirements.txt
```

*Lưu ý: Thư viện `spaCy` cần tải gói ngôn ngữ tiếng Anh sau khi cài đặt:*
```bash
python -m spacy download en_core_web_sm
```

### 2. Cấu hình Gemini API Key
Mở file [config.py](file:///d:/05-06_HK2/nlp/Hybrid/config.py) và điền API Key của bạn vào biến `GEMINI_API_KEY`, hoặc thiết lập biến môi trường trên hệ thống:

```powershell
# Trên Windows PowerShell
$env:GEMINI_API_KEY="YOUR_ACTUAL_API_KEY"
```

### 3. Chạy kiểm tra bằng CLI
Bạn có thể chạy thử nghiệm pipeline chấm điểm tích hợp 3 luồng với đề bài và bài luận mẫu trong thư mục `data/samples.py` bằng cách chạy:

```bash
python main.py
```

Kết quả chấm điểm chi tiết cùng nhận xét từ Gemini sẽ được hiển thị ngay trên terminal của bạn.

### 4. Khởi chạy Giao diện Web UI (Gradio)
Để sử dụng hệ thống một cách trực quan, hãy khởi động ứng dụng Web bằng cách chạy file [app.py](file:///d:/05-06_HK2/nlp/Hybrid/app.py):

```bash
python app.py
```

Sau khi khởi chạy thành công, giao diện sẽ xuất hiện tại địa chỉ local: [http://127.0.0.1:7860](http://127.0.0.1:7860). Giao diện Gradio được tùy biến CSS đẹp mắt, cho phép người dùng nhập đề bài, dán bài luận, nhấn nút "Score" để nhận kết quả chấm điểm trực quan và phản hồi bằng tiếng Việt.

---

## 📊 Mô tả Chi tiết Dữ liệu Đầu ra của Gemini (JSON Schema)

Khi thực hiện chấm điểm cuối cùng, Gemini sẽ trả về một cấu trúc dữ liệu JSON chuẩn xác như sau để tích hợp vào ứng dụng:

```json
{
  "final_scores": {
    "Task Achievement": 6.5,
    "Coherence & Cohesion": 6.0,
    "Vocabulary": 7.0,
    "Grammar": 6.5,
    "Overall": 6.5
  },
  "adjustment_reason": "Giải thích chi tiết lý do điều chỉnh hoặc đồng ý với điểm số từ DeBERTa...",
  "feedback_vietnamese": "Bài viết có luận điểm rõ ràng, tuy nhiên đoạn thân bài thứ 2 còn một số câu bị lệch đề (focus score thấp). Về mặt ngữ pháp cần hạn chế các lỗi chia động từ...",
  "confidence_percent": 90
}
```
