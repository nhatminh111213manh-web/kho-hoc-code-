🚀 kho-hoc-code-

✨ Kho lưu trữ cá nhân ghi lại quá trình học tập, nghiên cứu, thử nghiệm mô hình AI, bài tập thuật toán và các dự án phần mềm/IoT của Hứa Nhật Minh.

🤖 AI Engineer • 💻 Software Engineer • 📡 IoT Engineer

   

🎯 Giới thiệu

Repository này được xây dựng như một không gian làm việc và lưu trữ mã nguồn tập trung cho 3 hướng chính:

🤖 Trí tuệ nhân tạo (AI / ML / LLM): Xây dựng mô hình phân loại ảnh, mô hình ngôn ngữ nhỏ (Mini LLM), AI Agent và các bài toán ứng dụng thực tế.

💻 Kỹ thuật phần mềm (Software Engineering): Luyện tập cấu trúc dữ liệu, giải thuật, viết unit test và tổ chức mã nguồn sạch sẽ, dễ mở rộng.

📡 Hệ thống nhúng & IoT (IoT Engineering): Khu vực lưu trữ các kịch bản điều khiển, kết nối cảm biến, vi điều khiển và tích hợp phần cứng trong tương lai.

📂 Cấu trúc thư mục

kho-hoc-code-/
├── 🤖 AI/
│   ├── 🧠 cac_bai_toan_AI/          # Các bài toán AI thực hành & giao diện terminal
│   │   └── 📄 spatial_terminal.py
│   ├── ⚙️ model_AI/                 # Mã nguồn huấn luyện, dự đoán & kiểm thử mô hình
│   │   ├── 🤝 agent.py              # Logic AI Agent
│   │   ├── 📊 data.py               # Xử lý và nạp dữ liệu
│   │   ├── 🖼️ image_classifier.py   # Phân loại hình ảnh
│   │   ├── 💬 mini_llm.py           # Mô hình ngôn ngữ nhỏ (Mini LLM)
│   │   ├── 🧩 model.py              # Định nghĩa kiến trúc mô hình
│   │   ├── 🔮 predict.py            # Dự đoán / suy luận (inference)
│   │   ├── 🧪 test_image_classifier.py
│   │   ├── 🧪 test_mini_llm.py
│   │   ├── 📁 test_model/           # Bộ kiểm thử cho model & agent
│   │   ├── 📦 requirements.txt
│   │   └── 📦 requirements-vision.txt
│   └── 📦 requirements-mini-llm.txt
├── 🛠️ .vscode/                      # Cấu hình môi trường phát triển VS Code
├── 🚫 .gitignore                    # Bỏ qua __pycache__, data nặng, artifacts
└── 📝 README.md                     # Tài liệu tổng quan dự án

⚡ Hướng dẫn cài đặt & chạy nhanh

1️⃣ Tải repository về máy

git clone https://github.com/nhatminh111213manh-web/kho-hoc-code-.git
cd kho-hoc-code-

2️⃣ Tạo và kích hoạt môi trường ảo (Python)

python -m venv .venv

# 🪟 Windows
.venv\Scripts\activate

# 🐧 Linux / 🍎 macOS / ☁️ Codespaces
source .venv/bin/activate

3️⃣ Cài đặt thư viện cần thiết

# ⚙️ Cho phần AI / Model cơ bản
pip install -r AI/model_AI/requirements.txt

# 🖼️ Cho phần Computer Vision (nếu dùng)
pip install -r AI/model_AI/requirements-vision.txt

# 💬 Cho phần Mini LLM (nếu dùng)
pip install -r AI/requirements-mini-llm.txt

4️⃣ Chạy kiểm thử (Unit Tests)

pytest AI/model_AI/

🧰 Công nghệ & Công cụ sử dụng

Lĩnh vực

Công nghệ / Công cụ

🧑‍💻 Ngôn ngữ

Python, C/C++

🤖 AI / ML

Machine Learning, Computer Vision, Mini LLM, AI Agent

🧪 Kiểm thử

Pytest, Unit Testing

🛠️ Công cụ

Git, GitHub, GitHub Codespaces, VS Code

📡 IoT & Software

Đang tiếp tục mở rộng và cập nhật 🚀

🗺️ Lộ trình phát triển (Roadmap)

[x] ✅ Thiết lập kho lưu trữ và cấu trúc dự án AI cơ bản

[x] ✅ Xây dựng module phân loại ảnh, Mini LLM và AI Agent kèm unit test

[ ] 💻 Bổ sung thêm các dự án Software Engineering (API, Backend, kiến trúc hệ thống)

[ ] 📡 Thêm thư mục IoT (firmware, kết nối cảm biến, giao tiếp MQTT/HTTP)

[ ] 📚 Tích hợp tài liệu hướng dẫn chi tiết cho từng module

👨‍💻 Tác giả

Hứa Nhật Minh (@nhatminh111213manh-web)🤖 AI Engineer • 💻 Software Engineer • 📡 IoT Engineer

🌟 Nếu thấy repository này hữu ích, đừng quên để lại một ngôi sao (Star) nhé!
