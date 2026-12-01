# Nhiệm vụ cần hoàn thành — Day 18: Memory Systems for AI Agent

Tài liệu này tóm tắt toàn bộ các yêu cầu bắt buộc, tiêu chí kiểm chứng và phần mở rộng (bonus) mà sinh viên cần hoàn thành trong bài lab Day 18. Xem thêm thang điểm chấm bài chi tiết tại `Rubric.md`.

---

## 1. Mục tiêu bài lab

Xây dựng, kiểm thử và so sánh **2 AI Agent** trên cùng bộ dữ liệu tiếng Việt để đánh giá rõ trade-off giữa **độ nhớ dài hạn (cross-session recall)**, **chất lượng phản hồi**, và **chi phí token**:

- **`BaselineAgent`**: chỉ có short-term memory trong cùng một `thread_id`; khi sang thread mới phải quên toàn bộ fact cũ.
- **`AdvancedAgent`**: kết hợp đủ 3 lớp memory — **short-term memory**, **persistent memory (`User.md`)**, và **compact memory** (nén lịch sử khi hội thoại dài vượt ngưỡng).

> **Lưu ý về chế độ chạy:** Chế độ **offline** (deterministic, chạy được không cần API key) là **bắt buộc** để chạy benchmark và test. Chế độ **live** (gọi LLM thật qua LangChain/LangGraph) là phần **bonus**.

---

## 2. Phân biệt phần cho sẵn và phần KHÔNG chấm điểm

- **Cho sẵn (không cần sửa, không tính điểm):**
  - `src/config.py` — cấu hình chung (`LabConfig`, `load_config()`)
  - `src/model_provider.py` — khởi tạo chat model cho 6 provider ở live mode
  - `src/vi_text.py` — helper xử lý tiếng Việt (`normalize_text()`, `split_sentences()`, `find_known_locations()`)
- **Dữ liệu benchmark (không được sửa):**
  - `data/conversations.json`
  - `data/advanced_long_context.json`
- **Thư mục minh hoạ (không chấm điểm):**
  - `examples/` — demo Mem0 và LangGraph Memory để tham khảo/so sánh, không thay thế phần tự cài đặt trong `src/`.

---

## 3. Nhiệm vụ lập trình bắt buộc (5 file trong `src/`)

Nên triển khai lần lượt theo đúng thứ tự dưới đây:

### 3.1. Lớp memory cốt lõi — `src/memory_store.py`
- [ ] `estimate_tokens(text)`: hàm ước lượng token ổn định, dùng chung cho cả hai agent.
- [ ] `UserProfileStore`: quản lý file `User.md` riêng theo từng `user_id`, tối thiểu có `path_for()`, `read_text()`, `write_text()`, `edit_text()`, `file_size()` (có thể thêm `facts()`, `upsert_fact()`).
- [ ] `extract_profile_updates(message)`: trích xuất các fact ổn định liên quan đến nhóm `PROFILE_FIELDS` (tên, nơi ở, nghề nghiệp, style trả lời, mối quan tâm kỹ thuật, đồ uống, món ăn, thú cưng):
  - bỏ qua câu hỏi;
  - xử lý đúng tình huống **đính chính (correction)** để giữ fact mới nhất;
  - lọc bỏ **thông tin nhiễu** (ví dụ nơi chỉ đi họp, câu đùa).
- [ ] `summarize_messages(...)` và `CompactMemoryManager` (`append()`, `context()`, `compaction_count()`):
  - giữ nguyên `keep_messages` tin nhắn gần nhất;
  - khi tổng token vượt `threshold_tokens`, tóm tắt các tin nhắn cũ vào `summary`;
  - ghi nhận đúng số lần compaction cho từng thread.

### 3.2. Baseline Agent — `src/agent_baseline.py`
- [ ] Hoàn thiện `reply()`, `_reply_offline()`, `token_usage()`, `prompt_token_usage()`.
- [ ] Chỉ nhớ lịch sử trong cùng `thread_id`; **không** tạo/đọc `User.md` và **không** nhớ fact qua thread mới.
- [ ] `reply()` trả về `dict` có tối thiểu key `"response"` (`str`).

### 3.3. Advanced Agent — `src/agent_advanced.py`
- [ ] Hoàn thiện `reply()`, `_reply_offline()`, `_estimate_prompt_context_tokens()`, `_offline_response()`, `token_usage()`, `prompt_token_usage()`, `memory_file_size()`, `compaction_count()`.
- [ ] Luồng xử lý mỗi lượt:
  1. Trích xuất fact ổn định từ tin nhắn user và cập nhật vào `User.md`.
  2. Đưa tin nhắn vào `CompactMemoryManager` (tự động compact khi vượt ngưỡng).
  3. Ước lượng `prompt_tokens` từ `User.md` + `summary` + recent messages.
  4. Sinh câu trả lời khai thác được bộ nhớ dài hạn đã lưu (trả lời được các câu hỏi recall ở thread mới).
  5. Lưu phản hồi của agent và cập nhật các bộ đếm token.
- [ ] `reply()` trả về `dict` có tối thiểu key `"response"` (`str`).

### 3.4. Benchmark so sánh — `src/benchmark.py`
- [ ] Hoàn thiện `load_conversations()`, `recall_points()`, `heuristic_quality()`, `run_agent_benchmark()`, `format_rows()`, `main()`.
- [ ] Khi chạy `python src/benchmark.py`, chương trình in ra **2 bảng** so sánh `Baseline` và `Advanced`:
  - **Standard Benchmark** (`data/conversations.json`)
  - **Long-Context Stress Benchmark** (`data/advanced_long_context.json`)
- [ ] Mỗi bảng có đủ **6 cột bắt buộc**:
  1. `Agent tokens only`
  2. `Prompt tokens processed`
  3. `Cross-session recall` (mỗi `recall_question` hỏi ở **thread mới**; chấm `1` / `0.5` / `0`)
  4. `Response quality` (thang `0–5`)
  5. `Memory growth (bytes)`
  6. `Compactions`

### 3.5. Kiểm thử tự động — `src/test_agents.py`
- [ ] Hoàn thiện `make_config(tmp_path)` (trỏ `state_dir` vào `tmp_path` và giảm ngưỡng compact để test kích hoạt nhanh).
- [ ] Hoàn thiện tối thiểu 4 bài test cốt lõi và đảm bảo pass với `pytest src/test_agents.py -v`:
  - `test_user_markdown_read_write_edit`
  - `test_compact_trigger`
  - `test_cross_session_recall`
  - `test_compact_reduces_prompt_load_on_long_thread`
- [ ] Khuyến khích bổ sung thêm test với hội thoại ngoài `data/` (đính chính, follow-up, nhiễu) để chứng minh hệ thống không overfit vào dữ liệu mẫu.

---

## 4. Nhiệm vụ viết báo cáo (`REPORT.md`)

Tạo file `REPORT.md` ở thư mục gốc repo, trình bày ngắn gọn, rõ ràng các nội dung sau:

- [ ] **Cách chạy** benchmark và pytest.
- [ ] **Thiết kế hệ thống**: cách tách bạch `short-term`, `persistent` (`User.md`), `compact`, và **công thức `heuristic_quality`** đã dùng.
- [ ] **Bảng kết quả** của cả `Standard Benchmark` và `Long-Context Stress Benchmark`.
- [ ] **Phân tích trade-off**:
  - Vì sao `Advanced` đạt `Cross-session recall` tốt hơn `Baseline`.
  - Vì sao ở hội thoại ngắn `Advanced` có thể tốn token hơn `Baseline`.
  - Vì sao ở hội thoại dài `compact memory` giúp kéo giảm mạnh `Prompt tokens processed`.
  - File `User.md` tăng trưởng ra sao và các rủi ro đi kèm (phình to, lưu sai fact, xung đột dữ liệu).
- [ ] *(Nếu làm Bonus)* Giải thích bonus giải quyết vấn đề gì, cải thiện recall/token như thế nào và tạo thêm rủi ro gì.

---

## 5. Ràng buộc quan trọng khi nộp bài

- **Giữ nguyên interface scaffold**: không đổi tên file, tên lớp, tên hàm và chữ ký hàm có sẵn trong `src/` (ví dụ `BaselineAgent(config, force_offline)`, `AdvancedAgent(config, force_offline)`, `reply(user_id, thread_id, message)`, các field của `LabConfig`) để đảm bảo chấm tự động chạy được.
- **Không sửa dữ liệu trong `data/`** để làm đẹp kết quả benchmark.
- **Không hardcode rule chỉ khớp riêng các câu trong `data/`**: bài có thể được chấm trên bộ dữ liệu khác với tên người dùng, fact và cách diễn đạt khác.
- **Đảm bảo hai lệnh kiểm tra chạy sạch từ root repo:**
  ```bash
  python src/benchmark.py
  pytest src/test_agents.py -v
  ```

---

## 6. Mốc điểm & các hướng Bonus (90–100 điểm)

| Mốc điểm | Yêu cầu chính (chi tiết xem `Rubric.md`) |
|---|---|
| **0–60** | Đủ `Baseline` + `Advanced` (`User.md` + compact), benchmark chạy trên 2 bộ `data/`, có `REPORT.md`, giữ nguyên interface. |
| **60–75** | Benchmark đủ 6 cột trên cùng input + có đủ test cốt lõi (`User.md`, compact trigger, cross-session recall). |
| **75–90** | Chứng minh được tác động thực của compact lên `Prompt tokens processed` ở stress test; phân tích rõ trade-off ngắn/dài và rủi ro memory; có thêm case test ngoài `data/`. |
| **90–100** | Có ít nhất 1 mở rộng **Bonus** hữu ích và phân tích rõ lợi ích + rủi ro trong `REPORT.md`. |

Các hướng **Bonus** được khuyến khích:
- [ ] **Confidence threshold**: chỉ ghi vào `User.md` khi độ tin cậy đủ cao (ví dụ dựa theo `config.confidence_threshold`).
- [ ] **Memory decay**: giảm ưu tiên hoặc loại bỏ thông tin cũ ít được nhắc lại theo thời gian.
- [ ] **Entity extraction có cấu trúc**: tách fact gọn gàng theo từng trường trong `PROFILE_FIELDS`.
- [ ] **Conflict handling**: xử lý đính chính sạch sẽ, không giữ đồng thời fact cũ sai, tránh lưu nhầm câu hỏi.
- [ ] **Live mode với LLM thật**: hoàn thiện `_maybe_build_langchain_agent()` dùng `build_chat_model()` cho sẵn, kết hợp `create_agent`, `InMemorySaver`, tool đọc/ghi `User.md` và summarization middleware.
