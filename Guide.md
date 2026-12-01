# Hướng dẫn từng bước để hoàn thành Giai đoạn 2, Track 3, Day 18

Tài liệu này hướng dẫn các bạn hoàn thành bài lab của Day 18 theo đúng thứ tự hợp lý. Mục tiêu là làm được bài trong `src/` với một lộ trình rõ ràng từ setup, memory layer, đến benchmark.

## Bước 1. Đọc cấu trúc repo

Trước khi code, các bạn cần hiểu repo đang chia trách nhiệm như thế nào.

Trước khi đọc code, hãy dựng môi trường trước:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # chỉ làm offline: pip install python-dotenv tabulate pytest
```

- `src/` là phần các bạn phải hoàn thiện, trừ 3 file **cho sẵn**: `model_provider.py`, `config.py`, `vi_text.py`
- `data/` là input benchmark dùng chung

Việc đầu tiên nên làm là đọc nhanh các file sau:

1. `src/README.md`
2. `src/config.py` và `src/vi_text.py` (cho sẵn)
3. `src/memory_store.py`
4. `src/agent_baseline.py`
5. `src/agent_advanced.py`
6. `src/benchmark.py`
7. `src/test_agents.py`

## Bước 2. Đọc phần cấu hình cho sẵn

File: `src/config.py`, `src/model_provider.py` — **đã cài đặt sẵn, không cần sửa, không tính điểm.**

Hai file này lo phần hạ tầng để các bạn tập trung vào memory:

- `load_config()` đọc `.env`, tạo `state/`, trả về `LabConfig` với `state_dir`, `compact_threshold_tokens` (mặc định 600), `compact_keep_messages` (mặc định 4), `live_mode`, `confidence_threshold`
- mặc định chạy **offline**; live mode chỉ bật khi đặt `LLM_PROVIDER` và có API key
- `build_chat_model()` đã hỗ trợ 6 provider: `openai`, `custom`, `gemini`, `anthropic`, `ollama`, `openrouter`

Việc cần làm ở bước này: đọc để biết `LabConfig` có những field nào. Khi test, có thể tạo config riêng bằng `dataclasses.replace(load_config(), state_dir=tmp_path, compact_threshold_tokens=120)`.

## Bước 3. Làm lớp memory cơ bản

File cần làm: `src/memory_store.py`

Đây là phần cốt lõi của cả track. Các bạn cần hoàn thiện ba ý:

- ước lượng token đơn giản
- quản lý `User.md`
- compact memory cho hội thoại dài

### 3.1. `estimate_tokens()`

Không cần quá chính xác theo tokenizer thực. Một estimator heuristic ổn định là đủ để benchmark offline.

### 3.2. `UserProfileStore`

Agent advanced cần có nơi lưu thông tin bền vững của người dùng. Tối thiểu phải có:

- `path_for()`
- `read_text()`
- `write_text()`
- `edit_text()`
- `file_size()`

Nếu muốn tốt hơn, có thể thêm:

- `facts()`
- `upsert_fact()`

### 3.3. `extract_profile_updates()`

Các bạn cần trích được một số facts ổn định từ message người dùng. Danh sách field cần nhớ có sẵn trong `PROFILE_FIELDS` (đầu `memory_store.py`): tên, nơi ở, nghề nghiệp, style trả lời, mối quan tâm kỹ thuật, đồ uống, món ăn, thú cưng.

Không cần viết regex cho mọi cách nói tiếng Việt. Hai hướng đều hợp lệ:

- **đơn giản**: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm ghi chú trong `User.md`, khi recall thì tìm theo từ khoá; đính chính mới phải thay ghi chú cũ
- **có cấu trúc** (bonus "Entity extraction"): tách thành field theo `PROFILE_FIELDS`

`vi_text.py` có sẵn `normalize_text()`, `split_sentences()` và `find_known_locations()` để bớt phần xử lý chuỗi. Phần các bạn cần tự nghĩ là: câu nào là câu hỏi, câu nào là đính chính, câu nào là nhiễu.

### 3.4. `CompactMemoryManager`

Yêu cầu:

- giữ một số message gần nhất
- khi token vượt ngưỡng thì tóm tắt message cũ
- lưu số lần compaction để benchmark

## Bước 4. Hoàn thiện Baseline Agent

File cần làm: `src/agent_baseline.py`

Baseline agent phải thật sự “ngây thơ” ở mức hợp lý:

- nhớ trong cùng thread
- không có `User.md`
- không nhớ facts dài hạn qua thread mới

Các bạn cần hoàn thiện:

- `reply()`
- `_reply_offline()`
- `token_usage()`
- `prompt_token_usage()`
- (tuỳ chọn, bonus) `_maybe_build_langchain_agent()`

Điều quan trọng:

- baseline không nên giả vờ có long-term memory
- baseline phải là mốc so sánh công bằng cho advanced agent

## Bước 5. Hoàn thiện Advanced Agent

File cần làm: `src/agent_advanced.py`

Advanced agent phải có đủ ba lớp memory:

1. short-term memory
2. persistent memory bằng `User.md`
3. compact memory

Các bạn cần hoàn thiện:

- `reply()`
- `_reply_offline()`
- `_estimate_prompt_context_tokens()`
- `_offline_response()`
- (tuỳ chọn, bonus) `_maybe_build_langchain_agent()`

Khi làm phần này, hãy luôn tự hỏi:

- fact nào nên lưu vào `User.md`?
- fact nào chỉ nên giữ tạm trong thread?
- summary có đang làm mất thông tin quan trọng không?

## Bước 6. Làm benchmark

File cần làm: `src/benchmark.py`

Benchmark của các bạn phải có **hai phần**:

### 6.1. Standard Benchmark

Input:

- `data/conversations.json`

Mục tiêu:

- đo khả năng recall qua nhiều hội thoại bình thường
- so sánh baseline và advanced

### 6.2. Long-Context Stress Benchmark

Input:

- `data/advanced_long_context.json`

Mục tiêu:

- làm lộ tác động của compact memory khi hội thoại rất dài
- chứng minh rằng compact tối ưu chủ yếu ở `prompt tokens processed`

### 6.3. Các cột benchmark bắt buộc

- `Agent tokens only`
- `Prompt tokens processed`
- `Cross-session recall`
- `Response quality`
- `Memory growth (bytes)`
- `Compactions`

## Bước 7. Làm test pass

File cần làm: `src/test_agents.py`

Tối thiểu các bạn cần có test cho:

- `User.md` read/write/edit
- compact memory trigger
- cross-session recall
- prompt load giảm xuống khi compact hoạt động

Đây là phần giúp phân biệt giữa “trông có vẻ chạy được” và “đã kiểm chứng được hành vi memory”.

## Bước 8. Viết phần phân tích kết quả

Sau khi benchmark chạy được, các bạn cần viết ngắn gọn trong `REPORT.md` (kèm cách chạy và bảng kết quả):

- vì sao advanced có recall tốt hơn baseline
- vì sao advanced có thể tốn hơn ở hội thoại ngắn
- vì sao compact giúp advanced có lợi thế ở hội thoại dài
- file memory tăng trưởng ra sao và rủi ro gì đi kèm

## Bước 9. Bonus nếu muốn lên mức 90-100

Các hướng bonus có giá trị:

- confidence threshold trước khi ghi vào `User.md`
- memory decay cho thông tin cũ
- entity extraction có cấu trúc hơn
- chiến lược tránh lưu sai khi người dùng đặt câu hỏi thay vì cung cấp fact
- live mode với LLM thật: provider đã cho sẵn trong `model_provider.py`, các bạn chỉ cần nối `create_agent`, tool đọc/ghi `User.md` và summarization middleware

## Thứ tự triển khai ngắn gọn

Nếu muốn đi nhanh mà không lạc hướng, hãy theo đúng thứ tự này:

1. đọc `config.py`, `model_provider.py`, `vi_text.py` (cho sẵn)
2. `memory_store.py`
3. `agent_baseline.py`
4. `agent_advanced.py`
5. `benchmark.py`
6. `test_agents.py`
7. phân tích kết quả

Nếu các bạn giữ được thứ tự này, bài sẽ ổn định hơn rất nhiều so với việc nhảy thẳng vào benchmark khi memory layer còn chưa chắc chắn.
