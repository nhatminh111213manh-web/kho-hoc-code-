# RAG PDF local

Project thử nghiệm RAG chạy local: đọc PDF có lớp văn bản và TXT, chia nội dung
theo trang/đoạn, fit TF-IDF trên kho tài liệu, rồi truy xuất các đoạn phù hợp kèm
tên file, trang và điểm liên quan. Phần trả lời chỉ trích các đoạn tìm được; nếu
không có đoạn phù hợp, hệ thống nói rõ không tìm thấy thay vì tự bịa câu trả lời.

## Nạp dữ liệu

- Thả PDF vào `documents/` (có thể tạo thư mục con).
- Có thể điền nội dung thử vào file trống `documents/DU_LIEU_THU.txt`.
- PDF scan/chỉ có ảnh chưa được OCR; cần OCR trước. Bản này chưa đọc bảng Excel,
  Word hay ảnh.
- Dữ liệu chỉ được đọc khi chạy index; không gửi tới dịch vụ bên ngoài.

## Cài đặt và chạy

Từ thư mục gốc repo:

```bash
python -m pip install -r AI/cac_bai_toan_AI/rag_pdf/requirements.txt
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf index
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf ask "Chính sách nghỉ phép là gì?"
```

Thư mục PDF và chỉ mục có thể truyền tường minh:

```bash
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf index \
  --documents /duong-dan/toi-pdf --index-dir /duong-dan/toi-index
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf ask "câu hỏi" \
  --index-dir /duong-dan/toi-index --top-k 3
```

Lệnh `index` fit mô hình TF-IDF trên các đoạn trong tài liệu và lưu ma trận
vector thưa + metadata JSON vào `AI/model_AI/artifacts/rag_pdf_index/`. Chạy lại
`index` sau khi thêm/sửa tài liệu để cập nhật kho. Đây là huấn luyện bộ truy
xuất, không phải fine-tune trọng số LLM.

## Mối liên hệ với model hiện có

`AI/model_AI/mini_llm.py` là MiniLLM char-level nhỏ dùng để minh họa huấn luyện
sinh văn bản, không phải mô hình pretrained/production và không thể được biến
thành mô hình hỏi đáp chính xác chỉ bằng cách index PDF. RAG này dùng TF-IDF để
truy xuất và trả đoạn nguồn trực tiếp nhằm giữ câu trả lời có căn cứ. Fine-tune
MiniLLM sẽ cần dữ liệu QA đã được con người xác minh và đánh giá riêng; không nên
dùng nó để tự diễn đạt câu trả lời cho tài liệu doanh nghiệp nếu chưa đạt kiểm thử.

## Kiểm thử

```bash
python -m pytest -q AI/cac_bai_toan_AI/rag_pdf/test_rag_pdf.py
```
