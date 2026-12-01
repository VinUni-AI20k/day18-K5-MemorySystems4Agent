# Phase 2, Track 3, Day 18: Memory Systems for AI Agent

Trong Day 18 này, các bạn sẽ tập trung vào một câu hỏi rất thực tế: làm sao để AI agent **không chỉ trả lời tốt trong một lượt chat**, mà còn **nhớ đúng thông tin quan trọng qua nhiều phiên làm việc** mà vẫn kiểm soát được chi phí token.

Trong bài lab này, các bạn sẽ xây dựng và so sánh hai agent:

- `Baseline Agent`: chỉ có short-term memory trong cùng một thread
- `Advanced Agent`: có short-term memory, `User.md` bền vững, và compact memory để nén hội thoại dài

Mục tiêu cuối cùng không phải chỉ là “agent nhớ nhiều hơn”, mà là hiểu rõ trade-off giữa:

- độ nhớ dài hạn
- chất lượng phản hồi
- chi phí token
- độ phức tạp của hệ thống memory

## Các bạn sẽ làm gì trong track này?

Sau khi hoàn thành, các bạn cần có khả năng:

- phân biệt `short-term memory`, `persistent memory`, và `compact memory`
- xây dựng agent baseline và advanced trên cùng một benchmark
- lưu hồ sơ người dùng bằng `User.md`
- kích hoạt compact memory khi hội thoại dài vượt ngưỡng
- benchmark hai agent bằng cùng một bộ dữ liệu tiếng Việt
- đọc kết quả benchmark theo các chỉ số recall, token, memory growth, chất lượng phản hồi

## Cấu trúc codebase

```
.
├── README.md        # giới thiệu track (file này)
├── nhiemvu.md       # danh sách nhiệm vụ bắt buộc, checklist & ràng buộc nộp bài
├── Rubric.md        # tiêu chí chấm điểm
├── requirements.txt # dependencies (offline chỉ cần dotenv, tabulate, pytest)
├── examples/        # demo Mem0 & LangGraph Memory (minh hoạ, không chấm điểm)
├── data/            # dữ liệu benchmark dùng chung
│   ├── conversations.json
│   └── advanced_long_context.json
└── src/             # bản scaffold dành cho sinh viên (pseudocode + TODO)
    ├── model_provider.py  # cho sẵn: 6 provider cho live mode
    ├── config.py          # cho sẵn: đọc .env, LabConfig
    ├── vi_text.py         # cho sẵn: helper tiếng Việt (tách câu, địa danh)
    ├── memory_store.py
    ├── agent_baseline.py
    ├── agent_advanced.py
    ├── benchmark.py
    └── test_agents.py
```

Khi chạy, agent sẽ ghi trạng thái (ví dụ `state/profiles/<user>/User.md`) vào thư mục `state/`. Thư mục này đã nằm trong `.gitignore`.

### Vai trò từng file trong `src/`

Các file được liệt kê theo thứ tự nên đọc/triển khai. Ba file đầu đã **cho sẵn** (không cần sửa, không tính điểm) để các bạn tập trung vào memory layer:

| File | Vai trò | Thành phần chính |
|---|---|---|
| `model_provider.py` | **Cho sẵn.** Khởi tạo chat model cho từng provider (chỉ dùng ở live mode) | `ProviderConfig`, `normalize_provider()`, `build_chat_model()` |
| `config.py` | **Cho sẵn.** Cấu hình chung của lab | `LabConfig` (đường dẫn, ngưỡng compact, model chính + judge), `load_config()` |
| `vi_text.py` | **Cho sẵn.** Helper xử lý tiếng Việt | `normalize_text()`, `split_sentences()`, `find_known_locations()` |
| `memory_store.py` | Lõi memory layer | `estimate_tokens()`, `UserProfileStore` (read/write/edit `User.md`), `extract_profile_updates()`, `summarize_messages()`, `CompactMemoryManager` |
| `agent_baseline.py` | Agent A: chỉ nhớ trong cùng thread | `BaselineAgent.reply()`, `token_usage()`, `prompt_token_usage()` |
| `agent_advanced.py` | Agent B: short-term + `User.md` + compact | `AdvancedAgent.reply()`, `_reply_offline()`, `_estimate_prompt_context_tokens()`, `_offline_response()` |
| `benchmark.py` | So sánh hai agent trên hai bộ dữ liệu | `run_agent_benchmark()`, `recall_points()`, `heuristic_quality()`, `format_rows()` |
| `test_agents.py` | Kiểm chứng hành vi memory | test `User.md`, compact trigger, cross-session recall, giảm prompt load |

### Luồng xử lý một lượt của Advanced Agent

```
message người dùng
  → extract_profile_updates()      # trích fact ổn định: tên, nơi ở, nghề, style...
  → ghi vào User.md                # persistent memory
  → CompactMemoryManager.append()  # short-term memory, tự compact khi vượt ngưỡng
  → prompt = User.md + summary + recent messages
  → sinh câu trả lời → cập nhật bộ đếm token
```

Baseline Agent chỉ giữ danh sách message theo `thread_id`. Sang thread mới, nó **phải quên** toàn bộ fact cũ.

Cả hai agent nên có **chế độ offline** cho ra kết quả lặp lại được, để benchmark và test chạy được mà không cần API key. Chế độ live (LangChain/LangGraph) là phần mở rộng (bonus), không bắt buộc.

## Dữ liệu benchmark

| File | Nội dung | Mục tiêu |
|---|---|---|
| `data/conversations.json` | 10 hội thoại khoảng 10 lượt, user `dungct`, kèm `recall_questions` | Standard benchmark: đo recall qua nhiều phiên bình thường |
| `data/advanced_long_context.json` | 1 hội thoại 16 lượt rất dài, user `dungct_stress` | Long-context stress benchmark: ép compact xảy ra nhiều lần |

Mỗi hội thoại có dạng:

```json
{
  "id": "conv-01",
  "user_id": "dungct",
  "turns": ["...", "..."],
  "recall_questions": [
    { "question": "...", "expected_contains": ["DũngCT", "cà phê sữa đá"] }
  ]
}
```

`recall_questions` được hỏi ở **thread mới**. Điểm recall dựa trên số chuỗi trong `expected_contains` xuất hiện trong câu trả lời.

Dữ liệu cố tình chứa các tình huống khó:

- **correction**: nơi ở đổi giữa Đà Nẵng và Huế, agent phải giữ fact mới nhất
- **nhiễu**: "Hà Nội" chỉ là nơi đi họp, "product manager" chỉ là câu đùa
- **ngữ cảnh dài**: nhiều đoạn tin tức dài trong stress test để làm lộ chi phí prompt của baseline

## Provider hỗ trợ

`model_provider.py` (cho sẵn) đã hỗ trợ các provider sau. Các bạn chỉ cần tới phần này khi làm live mode:

- `openai`
- `custom` (OpenAI-compatible base URL)
- `gemini`
- `anthropic`
- `ollama`
- `openrouter`

Điều này quan trọng vì memory system không nên bị khóa vào một provider duy nhất.

## Chỉ số benchmark cần hiểu

Khi hoàn thiện bài, benchmark nên cho các cột sau. Hãy tính đúng theo định nghĩa để kết quả giữa các bạn so sánh được với nhau:

| Cột | Định nghĩa |
|---|---|
| `Agent tokens only` | Tổng token của chính cuộc hội thoại: tin nhắn user + câu trả lời của agent, không tính phần ngữ cảnh kéo theo |
| `Prompt tokens processed` | Tổng token ngữ cảnh đưa vào model qua **mọi** lượt (system prompt + memory + lịch sử được giữ + tin nhắn hiện tại) |
| `Cross-session recall` | Trung bình điểm recall trên các `recall_questions`; mỗi câu hỏi ở một thread mới; mỗi câu được 1 nếu chứa đủ `expected_contains`, 0.5 nếu chứa một phần, 0 nếu không chứa chuỗi nào |
| `Response quality` | Điểm 0–5: offline dùng heuristic tự định nghĩa (ghi rõ công thức trong báo cáo), live có thể dùng judge model |
| `Memory growth (bytes)` | Kích thước file memory (`User.md`) sau benchmark trừ trước benchmark; Baseline luôn là 0 |
| `Compactions` | Tổng số lần compact trên mọi thread |

Token có thể ước lượng bằng `estimate_tokens()`, nhưng phải dùng **cùng một cách đếm** cho cả hai agent.

Điểm quan trọng nhất của track này là:

- ở hội thoại ngắn, `Advanced` có thể tốn hơn `Baseline` về token usage
- ở hội thoại rất dài, compact memory nên giúp `Advanced` xử lý ngữ cảnh hiệu quả hơn đáng kể + tiết kiệm usage.

## Setup môi trường

Các bạn cần chuẩn bị môi trường Python `>= 3.11`. Chế độ offline (đủ để làm toàn bộ phần bắt buộc) chỉ cần `python-dotenv`, `tabulate`, `pytest`; các gói LangChain/LangGraph/provider chỉ cần cho live mode.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nếu muốn chạy chế độ live với LLM thật, hãy tạo file `.env` ở root repo (đã nằm trong `.gitignore`). `config.py` đọc `LLM_PROVIDER`, `LLM_MODEL` và API key theo provider (danh sách đầy đủ trong docstring `load_config()`). Ví dụ:

```
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=...
```

## Chạy benchmark và test

Sau khi hoàn thiện `src/`, chạy từ root repo:

```bash
python src/benchmark.py
```

```bash
pytest src/test_agents.py -v
```

Benchmark cần in ra hai bảng: **Standard Benchmark** và **Long-Context Stress Benchmark**. Mỗi bảng so sánh Baseline với Advanced theo đủ 6 cột trong phần "Chỉ số benchmark cần hiểu".

## Cách dùng repo này

- đọc nhanh toàn bộ yêu cầu và checklist nộp bài trong `nhiemvu.md`
- làm bài trong `src/` và viết báo cáo phân tích kết quả tại `REPORT.md`
- dùng `data/` làm benchmark input (không chỉnh sửa dữ liệu mẫu)
- **giữ nguyên** tên file, tên lớp, tên hàm và chữ ký đã có trong scaffold (ví dụ `BaselineAgent(config, force_offline)`, `reply(user_id, thread_id, message)`, các field của `LabConfig`), vì bài có thể được chấm tự động bằng bộ dữ liệu khác với `data/`
- không viết rule chỉ khớp riêng các câu trong `data/`: agent cần nhớ đúng với người dùng, fact và cách diễn đạt khác

## Ví dụ minh hoạ trong `examples/` (không chấm điểm)

Thư mục `examples/` có các demo minh hoạ (Mem0 chạy trên `data/conversations.json` và demo LangGraph kết hợp Redis + Chroma). Đây là phần **minh hoạ thêm, không phải assignment**: phần bắt buộc trong `src/` vẫn phải tự cài đặt. Các gói phụ thuộc riêng cho thư mục này nằm trong `examples/requirements.txt`; xem hướng dẫn và bảng so sánh trong `examples/README.md`.

## Tài liệu nên đọc tiếp

- `nhiemvu.md`: tóm tắt đầy đủ nhiệm vụ sinh viên cần hoàn thành, checklist kiểm tra và yêu cầu nộp bài
- `Rubric.md`: tiêu chí chấm điểm và bonus

Track này được thiết kế để các bạn không chỉ “dùng agent”, mà còn bắt đầu nghĩ như một người thiết kế **memory system** cho agent production.
