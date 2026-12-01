#!/usr/bin/env python3
"""Demo Mem0 (bản open-source, mem0ai 2.x) + Google Gemini trên dữ liệu của lab.

MINH HOẠ — không phải assignment, không tính điểm. Phần bắt buộc trong `src/` vẫn phải tự cài đặt.

Chạy từ root repo:

    pip install -r examples/requirements.txt
    export GEMINI_API_KEY=...          # tạo tại https://aistudio.google.com/apikey
    python examples/mem0_demo.py --convs 6

Gemini được dùng cho cả ba việc: Mem0 rút fact (LLM), Mem0 tạo embedding, và trả lời câu hỏi từ memory.

Demo làm 3 việc:
1. Đưa từng hội thoại trong `data/conversations.json` vào Mem0 bằng `Memory.add()`.
   Mem0 gọi Gemini để rút fact rồi lưu vào vector store (Qdrant chạy local, nằm trong `state/`).
2. Ở một "phiên mới", với mỗi `recall_questions`: `Memory.search()` lấy memory liên quan, rồi Gemini
   trả lời chỉ dựa trên các memory đó. Kiểm tra fact kỳ vọng như cột Cross-session recall của lab.
3. Soi tình huống đính chính: từ bản 2.0, `add()` của Mem0 chỉ THÊM memory (không UPDATE/DELETE),
   nên fact cũ (Đà Nẵng, backend engineer) vẫn nằm cạnh fact mới; agent phải tự chọn fact mới hơn.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable

# Tắt telemetry của Mem0; biến này phải được đặt trước khi import mem0.
os.environ.setdefault("MEM0_TELEMETRY", "False")

from gemini_utils import (  # noqa: E402
    GEMINI_EMBED_DIMS,
    answer_with_memory,
    gemini_api_key,
    gemini_embed_model,
    gemini_model,
    make_client,
    require_gemini_key,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "conversations.json"
STATE_DIR = ROOT / "state" / "examples" / "mem0"  # state/ đã nằm trong .gitignore
DEFAULT_USER_ID = "demo_dungct"

CUSTOM_INSTRUCTIONS = (
    "Ghi mỗi memory bằng tiếng Việt, ngắn gọn. Giữ nguyên tên riêng, địa danh, tên nghề, "
    "món ăn và đồ uống đúng như người dùng viết. Không lưu câu hỏi hay câu nói đùa thành fact."
)

# Các fact có đính chính trong dataset: dùng để soi Mem0 giữ fact cũ hay không.
WATCHED_FACTS = {
    "Nơi ở": ("Đà Nẵng", "Huế"),
    "Nghề nghiệp": ("backend engineer", "MLOps engineer"),
}

AnswerFn = Callable[[str, str], str]


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(ROOT / ".env", override=False)


def build_config(provider: str = "gemini") -> dict[str, Any]:
    """Cấu hình Mem0 OSS: LLM + embedder, Qdrant local, history SQLite trong state/.

    Mặc định dùng Gemini cho cả LLM và embedding. `openai` / `ollama` giữ lại làm lựa chọn thay thế.
    """

    provider = provider.lower()
    if provider == "gemini":
        api_key = gemini_api_key()
        # Model mặc định của Mem0 cho Gemini (gemini-2.0-flash) đã ngừng hoạt động, nên luôn đặt model tường minh.
        llm = {"provider": "gemini", "config": {"model": gemini_model(), "api_key": api_key, "max_tokens": 8192}}
        embedder = {
            "provider": "gemini",
            "config": {"model": gemini_embed_model(), "embedding_dims": GEMINI_EMBED_DIMS, "api_key": api_key},
        }
        dims = GEMINI_EMBED_DIMS
    elif provider == "openai":
        llm = {"provider": "openai", "config": {}}
        embedder = {"provider": "openai", "config": {"model": "text-embedding-3-small"}}
        dims = 1536
    elif provider == "ollama":
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        llm = {"provider": "ollama", "config": {"model": os.getenv("OLLAMA_MODEL", "llama3.1"), "ollama_base_url": base_url}}
        embedder = {
            "provider": "ollama",
            "config": {"model": "nomic-embed-text", "embedding_dims": 768, "ollama_base_url": base_url},
        }
        dims = 768
    else:
        raise SystemExit(f"Provider không hỗ trợ trong demo: {provider} (chọn gemini | openai | ollama)")

    return {
        "llm": llm,
        "embedder": embedder,
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "lab_mem0_demo",
                "path": str(STATE_DIR / f"qdrant-{provider}"),  # mỗi provider một store vì số chiều embedding khác nhau
                "on_disk": True,
                "embedding_model_dims": dims,
            },
        },
        "history_db_path": str(STATE_DIR / f"history-{provider}.db"),
        "custom_instructions": CUSTOM_INSTRUCTIONS,
    }


def _results(response: Any) -> list[dict[str, Any]]:
    """mem0ai 2.x trả về {"results": [...]}; chấp nhận cả list cho chắc."""

    if isinstance(response, dict):
        return list(response.get("results") or [])
    return list(response or [])


def _points(text: str, expected: list[str]) -> tuple[float, list[str]]:
    found = [e for e in expected if _norm(e) in _norm(text)]
    return (1.0 if len(found) == len(expected) else (0.5 if found else 0.0)), found


def _memory_block(hits: list[dict[str, Any]]) -> str:
    """Memory kèm created_at để LLM có căn cứ chọn fact mới hơn khi mâu thuẫn."""

    return "\n".join(f"- [{h.get('created_at', '?')}] {h.get('memory')}" for h in hits)


def run_demo(memory: Any, conversations: list[dict[str, Any]], user_id: str, top_k: int = 5,
             answer_fn: AnswerFn | None = None, out: Callable[[str], None] = print) -> dict[str, Any]:
    memory.delete_all(user_id=user_id)  # chạy lại từ đầu mỗi lần demo
    scope = {"user_id": user_id}  # search()/get_all() của mem0 2.x nhận user_id trong filters
    retrieval_points: list[float] = []
    answer_points: list[float] = []

    out(f"== 1-2. Nạp {len(conversations)} hội thoại và hỏi lại ở phiên mới (user_id={user_id})")
    for conv in conversations:
        messages = [{"role": "user", "content": turn} for turn in conv["turns"]]
        added = _results(memory.add(messages, user_id=user_id, metadata={"conversation": conv["id"]}))
        out(f"\n[{conv['id']}] {len(messages)} tin nhắn → Mem0 thêm {len(added)} memory")
        for item in added:
            out(f"   + {item.get('memory')}")

        for q in conv.get("recall_questions", []):
            expected = q["expected_contains"]
            hits = _results(memory.search(q["question"], filters=scope, top_k=top_k))
            point, found = _points(" ".join(str(h.get("memory", "")) for h in hits), expected)
            retrieval_points.append(point)
            out(f"   ? {q['question']}")
            for h in hits[:3]:
                score = h.get("score")
                out(f"       {score:.2f}  {h.get('memory')}" if isinstance(score, (int, float)) else f"       {h.get('memory')}")
            out(f"     memory tìm được chứa {len(found)}/{len(expected)} fact kỳ vọng")
            if answer_fn is not None:
                answer = answer_fn(q["question"], _memory_block(hits))
                point, found = _points(answer, expected)
                answer_points.append(point)
                out(f"     Gemini: {answer.replace(chr(10), ' ')}")
                out(f"     → câu trả lời chứa {len(found)}/{len(expected)} fact kỳ vọng: {found}")

    def _avg(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    out(f"\nRecall trên memory tìm được: {_avg(retrieval_points):.1%} ({len(retrieval_points)} câu hỏi)")
    if answer_fn is not None:
        out(f"Recall trên câu trả lời của Gemini: {_avg(answer_points):.1%}")
    out("(So khớp chuỗi tiếng Việt; nếu model diễn đạt lại bằng tiếng Anh thì điểm này sẽ thấp hơn thực tế.)")

    out("\n== 3. Đính chính: Mem0 2.x chỉ ADD, fact cũ có còn không?")
    memories = _results(memory.get_all(filters=scope, top_k=500))
    out(f"Tổng số memory của {user_id}: {len(memories)}")
    for label, values in WATCHED_FACTS.items():
        related = [m for m in memories if any(_norm(v) in _norm(str(m.get("memory"))) for v in values)]
        out(f"- {label}:")
        for m in related:
            out(f"    • {m.get('memory')}  (created_at={m.get('created_at')})")

    question = "Hiện tại mình đang ở đâu?"
    hits = _results(memory.search(question, filters=scope, top_k=top_k))
    out(f"\nXếp hạng khi hỏi «{question}»:")
    for h in hits:
        score = h.get("score")
        out(f"    {score:.2f}  {h.get('memory')}" if isinstance(score, (int, float)) else f"    {h.get('memory')}")
    if answer_fn is not None:
        out(f"Gemini (được dặn ưu tiên fact mới hơn theo created_at): {answer_fn(question, _memory_block(hits))}")
    else:
        out("→ Agent phải tự chọn fact mới nhất (ví dụ dựa vào created_at) khi đưa vào prompt.")

    return {"retrieval_recall": _avg(retrieval_points), "answer_recall": _avg(answer_points) if answer_fn else None,
            "questions": len(retrieval_points), "memories": len(memories)}


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="Demo Mem0 + Gemini trên dữ liệu lab (minh hoạ, không chấm điểm)")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "openai", "ollama"],
                        help="LLM + embedding cho Mem0 (mặc định: gemini)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--convs", type=int, default=0, help="Chỉ chạy N hội thoại đầu (0 = tất cả)")
    parser.add_argument("--user-id", default=DEFAULT_USER_ID)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-answer", action="store_true", help="Không gọi Gemini để trả lời, chỉ xem memory tìm được")
    args = parser.parse_args()

    try:
        from mem0 import Memory
    except ImportError:
        raise SystemExit("Chưa cài mem0ai. Chạy: pip install -r examples/requirements.txt")

    if args.provider == "gemini" or not args.no_answer:
        require_gemini_key()
    if args.provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Thiếu OPENAI_API_KEY cho --provider openai.")

    answer_fn = None
    if not args.no_answer:
        client = make_client(require_gemini_key())
        answer_fn = lambda question, memory_text: answer_with_memory(client, question, memory_text)  # noqa: E731

    conversations = json.loads(args.data.read_text(encoding="utf-8"))
    if args.convs > 0:
        conversations = conversations[: args.convs]

    print(f"Gemini model: {gemini_model()} · embedding: {gemini_embed_model()} · Mem0 provider: {args.provider}\n")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    memory = Memory.from_config(build_config(args.provider))
    try:
        run_demo(memory, conversations, args.user_id, top_k=args.top_k, answer_fn=answer_fn)
    finally:
        memory.close()  # đóng SQLite lịch sử
        qdrant = getattr(getattr(memory, "vector_store", None), "client", None)
        if qdrant is not None and hasattr(qdrant, "close"):
            qdrant.close()  # Memory.close() không đóng Qdrant local; đóng tay để tránh cảnh báo khi thoát
    print(f"\nDữ liệu Mem0 của demo nằm trong {STATE_DIR.relative_to(ROOT)}/ (đã được .gitignore).")


if __name__ == "__main__":
    sys.exit(main())
