# Ví dụ minh hoạ: Mem0 (dùng Google Gemini)

> **Đây là phần minh hoạ thêm, không phải assignment và không tính điểm.** Phần bắt buộc trong `src/` vẫn phải tự cài đặt theo `Rubric.md`. Các bạn có thể dùng kết quả ở đây để so sánh trong `REPORT.md`.

Lab yêu cầu tự xây memory (`User.md` + compact memory) để thấy rõ đánh đổi giữa recall và token. Trong thực tế đã có các thư viện làm sẵn phần này. Demo dưới đây chạy Mem0 trên **cùng** `data/conversations.json` của lab, để xem nó xử lý ra sao, nhất là các tình huống đính chính "Đà Nẵng → Huế" và "backend engineer → MLOps engineer". LLM dùng trong demo là **Google Gemini**.

| File | Nội dung |
|---|---|
| `mem0_demo.py` | Mem0 bản open-source (`mem0ai` 2.x), chạy local với Qdrant; Gemini rút fact, tạo embedding và trả lời |
| `gemini_utils.py` | Đọc Gemini API key, chọn model, hàm trả lời câu hỏi chỉ dựa trên memory |
| `requirements.txt` | Gói riêng cho thư mục này; không cần cài khi làm bài |

## Chuẩn bị

```bash
pip install -r examples/requirements.txt
```

Tạo Gemini API key tại [Google AI Studio](https://aistudio.google.com/apikey), rồi đặt vào `.env` ở root repo (file này đã được `.gitignore`):

```
GEMINI_API_KEY=...
```

`GOOGLE_API_KEY` cũng được chấp nhận thay cho `GEMINI_API_KEY`. Có thể đổi model bằng biến môi trường:

| Biến | Mặc định | Ghi chú |
|---|---|---|
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Rẻ và nhanh; đổi sang `gemini-3.8-flash` nếu muốn chất lượng cao hơn |
| `GEMINI_EMBED_MODEL` | `models/gemini-embedding-001` | Embedding văn bản, 768 chiều |

## So sánh với `User.md` của lab

| | `User.md` của lab | Mem0 (open-source) |
|---|---|---|
| Lưu ở đâu | File markdown, mỗi user một file | Vector store (Qdrant local) + SQLite lịch sử |
| Ai rút fact | Rule do sinh viên viết, chạy offline | Gemini, một lần gọi cho mỗi `add()` |
| Khi có đính chính | Ghi đè, giá trị cũ vào log | Chỉ **thêm**: fact cũ và mới cùng tồn tại, việc chọn fact đúng dồn sang lúc trả lời |
| Lấy lại khi trả lời | Đưa cả hồ sơ vào prompt | `search()` theo độ liên quan, Gemini đọc kết quả |
| Key cần có | Không | `GEMINI_API_KEY` |

Điểm đáng chú ý nhất cho bài lab: từ bản 2.0, `Memory.add()` của Mem0 chỉ thêm memory, không còn tự UPDATE/DELETE fact cũ. Demo đưa memory kèm `created_at` cho Gemini và dặn ưu tiên fact mới hơn; đó là việc agent phải tự làm khi dùng Mem0.

## Chạy demo

```bash
python examples/mem0_demo.py --convs 6
```

- Gemini làm cả ba việc: LLM rút fact cho Mem0, embedding cho vector store, và trả lời câu hỏi từ memory tìm được.
- `--no-answer`: bỏ bước Gemini trả lời, chỉ xem memory tìm được.
- `--provider openai | ollama`: dùng LLM/embedding khác cho Mem0 (bước trả lời vẫn dùng Gemini trừ khi có `--no-answer`). `ollama` cần cài thêm gói `ollama` và `ollama pull llama3.1 nomic-embed-text`.
- `--convs N`: chỉ chạy N hội thoại đầu. `--user-id`, `--top-k`: tuỳ chọn khác.
- Dữ liệu (Qdrant + SQLite) nằm trong `state/examples/mem0/`, đã được `.gitignore`. Mỗi lần chạy, demo xoá memory cũ của user demo rồi nạp lại từ đầu.
- Telemetry của Mem0 được tắt sẵn (`MEM0_TELEMETRY=False`).
- Mem0 sẽ in cảnh báo thiếu spaCy/fastembed. Đó là phần tìm kiếm theo từ khoá (BM25) và entity, không bắt buộc. Muốn bật thì cài `pip install "mem0ai[nlp]"`.

Demo in ra: memory được thêm sau mỗi hội thoại; top memory và câu trả lời của Gemini cho từng câu recall; tỉ lệ recall trên memory và trên câu trả lời; danh sách memory về nơi ở và nghề nghiệp (thấy cả fact cũ lẫn fact mới); câu trả lời cho "Hiện tại mình đang ở đâu?".

## Lưu ý

- Demo gửi dữ liệu tới Google (Gemini). Dataset của lab là dữ liệu giả lập; không thử bằng dữ liệu thật của người dùng.
- Không dùng model mặc định của Mem0 cho Gemini (`gemini-2.0-flash`): model này đã ngừng hoạt động từ 06/2026, nên demo luôn đặt model tường minh qua `GEMINI_MODEL`.
- Key miễn phí của Gemini có giới hạn số request mỗi phút. Nếu gặp lỗi 429, chạy ít hội thoại hơn (`--convs 3`) hoặc chờ một lúc rồi chạy lại.
- Tỉ lệ recall trong demo so khớp chuỗi tiếng Việt như benchmark của lab. Model có thể diễn đạt lại ("iced milk coffee" thay vì "cà phê sữa đá"), nên con số chỉ để tham khảo; nên đọc câu trả lời được in ra.
- Demo được viết theo `mem0ai` 2.2.1 và `google-genai` 3.6.1. API của Mem0 thay đổi nhanh (bản 2.0 đổi chữ ký `search()`: user id nằm trong `filters`, và chuyển sang chỉ thêm), vì vậy `requirements.txt` giới hạn major version.
