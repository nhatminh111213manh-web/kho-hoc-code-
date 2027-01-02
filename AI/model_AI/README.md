# AI Problem-Solving Workspace

Workspace gồm một agent dùng Google Gemini để hỗ trợ bài toán lập trình, thuật toán,
toán học và dữ liệu/ML; một MiniLLM PyTorch để thử nghiệm sinh văn bản; một bộ phân
loại mua hàng; và model ảnh mèo/chó dùng TensorFlow/Keras. Agent có thể
kiểm tra kết quả bằng cách đọc file, tìm kiếm và chạy lệnh phát triển trong workspace.

## Cài đặt

```bash
python -m pip install -r AI/model_AI/requirements.txt
export GEMINI_API_KEY="api-key-cua-ban"
```

## Chạy agent

```bash
python -m AI.model_AI.agent "Viết và kiểm thử thuật toán tìm đường đi ngắn nhất"
python -m AI.model_AI.agent --prompt "Kiểm tra lỗi và chạy test" --max-rounds 8
python -m AI.model_AI.agent --chat
```

## Chat tương tác

```bash
python -m AI.model_AI.agent --chat
```

Agent mặc định chỉ thao tác trong thư mục `AI/`. Mô hình, báo cáo, dự đoán và cache
Fashion-MNIST mặc định cũng được lưu dưới `AI/artifacts/` và `AI/data/`.

Trong chế độ chat, tool và kết quả công cụ được hiển thị trực tiếp. Dùng
`--quiet-tools` để chỉ hiển thị câu trả lời cuối.

Agent có thể:

- Lập kế hoạch nhiều bước và theo dõi trạng thái từng bước.
- Tìm mã theo regex bằng `search_text`.
- Xem diff thay đổi bằng `git_diff`.
- Kiểm tra phạm vi thay đổi trước và sau khi sửa code.

## Model ảnh mèo/chó

Cài TensorFlow riêng cho bài toán ảnh:

```bash
python -m pip install -r AI/model_AI/requirements-vision.txt
```

Đặt ảnh vào thư mục theo nhãn; mỗi lớp cần ít nhất 3 ảnh:

```text
dataset/
  cat/
  dog/
```

Huấn luyện MobileNetV2 pretrained trên ImageNet, fine-tune các lớp cuối và đánh giá
trên tập test được tách riêng theo từng lớp:

```bash
python -m AI.model_AI.image_classifier train --data-dir dataset
python -m AI.model_AI.image_classifier predict --image path/to/photo.jpg
```

Model và metadata lớp/metrics được lưu tại `AI/model_AI/artifacts/`. Có thể truyền
`--epochs`, `--fine-tune-epochs`, `--batch-size` và `--seed` cho lệnh `train`.
Mặc định cần tải weights ImageNet lần đầu; `--weights none` tắt pretrained weights
nhưng thường cần nhiều dữ liệu và thời gian huấn luyện hơn.

Không có dataset ảnh trong workspace, vì vậy cần cung cấp ảnh mèo/chó thật trước khi
huấn luyện. Mô hình pretrained không được xem là đã được tinh chỉnh trên dataset của
bạn. Kết quả tốt phụ thuộc chất lượng, độ đa dạng và tính đại diện của ảnh; cần kiểm tra
false positives/negatives trước khi sử dụng thực tế.

## Kiểm tra công cụ

```bash
python -m pytest -q AI/model_AI/test_image_classifier.py \
  AI/model_AI/test_model AI/model_AI/test_mini_llm.py
```

## Học online từ phản hồi

Mô hình có thể cập nhật nhanh bằng dữ liệu mới đã có nhãn thật (ví dụ kết quả mua hàng
đã xác nhận). Không dùng dự đoán của chính mô hình làm nhãn phản hồi. Để luôn chọn
mô hình có thể cập nhật từng đợt, cấu hình `models_to_try=["online_sgd"]`:

```python
from model import ModelConfig, PurchaseClassifierEngine

engine = PurchaseClassifierEngine(
    ModelConfig(models_to_try=["online_sgd"], enable_tuning=False)
)
engine.fit(X_train, y_train, X_val, y_val)
engine.learn_from_feedback(X_feedback, y_feedback)
engine.save("artifacts/purchase_model.joblib")
```

Sau khi tải lại, mô hình tiếp tục dùng trọng số đã cập nhật. Các mô hình không hỗ trợ
học online sẽ từ chối phản hồi thay vì âm thầm bỏ qua.

## Thử nghiệm MiniLLM PyTorch

Đây là mô hình decoder nhỏ tự khởi tạo để thử định dạng suy luận có giám sát, không
phải mô hình ngôn ngữ có năng lực tổng quát. PyTorch được tách thành dependency riêng:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu -r AI/requirements-mini-llm.txt
python AI/model_AI/mini_llm.py --epochs 120 --question "What is 4 plus 7?"
```

Mặc định script tạo dữ liệu phép cộng tổng hợp, giữ một phần làm holdout, in exact-match
answer và sinh riêng hai trường `reasoning`/`answer`. Có thể dùng dữ liệu JSONL của bạn:

```bash
python AI/model_AI/mini_llm.py --data AI/data/mini_llm_examples.jsonl --epochs 200
```

Mỗi dòng JSONL có cấu trúc:

```json
{"question":"What is 2 plus 3?","reasoning":"2 plus 3 equals 5.","answer":"5"}
```

`reasoning` là văn bản mô hình được huấn luyện để sinh, không phải bằng chứng rằng các
bước đó đúng hoặc phản ánh một quá trình suy nghĩ nội bộ đáng tin cậy. Đây chỉ là demo
char-level; không dùng kết quả cho quyết định thực tế.

## RAG truy xuất tài liệu PDF

Bộ truy xuất RAG hiện hỗ trợ PDF có lớp văn bản và TXT. Đặt tài liệu vào
`AI/cac_bai_toan_AI/rag_pdf/documents/`, sau đó cài dependencies và lập chỉ mục:

```bash
python -m pip install -r AI/cac_bai_toan_AI/rag_pdf/requirements.txt
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf index
python -m AI.cac_bai_toan_AI.rag_pdf.rag_pdf ask "Câu hỏi về tài liệu"
```

Chỉ mục đã fit được lưu trong `AI/model_AI/artifacts/rag_pdf_index/`. Có thể
truyền `--documents` để đọc từ thư mục khác. Đây là TF-IDF retriever được fit
trên corpus, không phải fine-tune MiniLLM hay mô hình ngôn ngữ pretrained.
Thư mục PDF hiện cần có tài liệu thực trước khi chạy lệnh `index`; không dùng
dữ liệu ví dụ phép cộng trong `AI/data/mini_llm_examples.jsonl` để huấn luyện
RAG vì dữ liệu đó không chứa kiến thức tài liệu cần truy xuất.

## Giới hạn an toàn

- Chỉ truy cập file trong thư mục `--workspace`.
- Chỉ chạy các lệnh phát triển trong danh sách cho phép.
- Từ chối lệnh phá hoại như `rm`, `sudo`, `chmod`, `curl`, `wget`.
- Không đặt API key trong mã nguồn hoặc commit.
- Agent gọi Gemini qua API; agent không tự huấn luyện lại trọng số của Gemini.
- Bộ dữ liệu tổng hợp và benchmark không chứng minh hiệu năng trên dữ liệu thực tế.
