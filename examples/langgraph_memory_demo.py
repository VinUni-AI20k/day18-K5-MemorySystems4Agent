import uuid
from typing import Annotated, TypedDict

import chromadb
import redis
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ==========================================
# 1. KHỞI TẠO STORAGE (REDIS + CHROMA)
# ==========================================
class InMemoryRedis:
    """Fallback khi máy chưa bật Redis server thật."""
    def __init__(self):
        self._store: dict[str, dict[str, str]] = {}

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._store.get(key, {}))

    def hset(self, key: str, mapping: dict[str, str]):
        self._store.setdefault(key, {}).update(mapping)

    def expire(self, key: str, seconds: int):
        pass  # Bỏ qua TTL ở chế độ giả lập


def init_redis():
    try:
        client = redis.Redis(host="localhost", port=6379, decode_responses=True)
        client.ping()
        print("[Storage] Đã kết nối Redis server thật.")
        return client
    except Exception:
        print("[Storage] Không tìm thấy Redis local -> Dùng InMemoryRedis để demo.")
        return InMemoryRedis()


redis_client = init_redis()
chroma_client = chromadb.Client()

# Hai collection riêng biệt cho Episodic & Semantic memory
episodes_col = chroma_client.get_or_create_collection(name="episodes")
semantic_col = chroma_client.get_or_create_collection(name="semantic_knowledge")

# Nạp sẵn một ít tri thức nền (Domain Knowledge) vào Semantic Memory
semantic_col.add(
    ids=["doc_1", "doc_2"],
    documents=[
        "Khi gặp lỗi CUDA Out of Memory (OOM) trong PyTorch, nên giảm batch_size, dùng gradient accumulation hoặc mixed precision (fp16/bf16).",
        "Redis dùng cấu trúc Hash để lưu user preferences cho tốc độ đọc O(1) theo user_id.",
    ],
)

# Khởi tạo LLM (có thể đổi sang ChatOpenAI nếu muốn)
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)


# ==========================================
# 2. ĐỊNH NGHĨA STATE & SCHEMA TRÍCH XUẤT
# ==========================================
class MemoryState(TypedDict):
    user_id: str
    messages: Annotated[list[BaseMessage], add_messages]  # Short-term
    user_profile: dict[str, str]                          # Long-term (Redis)
    episodes: list[dict]                                  # Episodic (Chroma)
    semantic_hits: list[str]                              # Semantic (Chroma)
    memory_budget: int                                    # Tokens left


class FactItem(BaseModel):
    key: str = Field(description="Tên thuộc tính ngắn gọn, vd: name, favorite_language, learning_topic")
    value: str = Field(description="Giá trị thông tin của người dùng")


class ExtractedMemory(BaseModel):
    facts: list[FactItem] = Field(
        default_factory=list,
        description="Các thông tin bền vững về người dùng (tên, sở thích, kỹ năng, mục tiêu)",
    )
    episode_summary: str = Field(
        default="",
        description="Tóm tắt 1 câu về sự kiện/vấn đề vừa xảy ra trong lượt trao đổi này",
    )


extractor_llm = llm.with_structured_output(ExtractedMemory)


def estimate_tokens(text: str) -> int:
    """Ước lượng nhanh số token (~4 ký tự / token)."""
    return max(1, len(text) // 4)


# ==========================================
# 3. CÁC LANGGRAPH NODES
# ==========================================
def load_memory(state: MemoryState) -> dict:
    """Bước 1: Đọc đồng thời 3 loại bộ nhớ dài hạn khi bắt đầu lượt."""
    uid = state["user_id"]
    query = state["messages"][-1].content

    # 1. Long-term profile từ Redis
    profile = redis_client.hgetall(f"user:{uid}:profile")

    # 2. Relevant episodes từ Chroma (lọc theo user_id)
    episodes = []
    if episodes_col.count() > 0:
        res = episodes_col.query(
            query_texts=[query],
            n_results=min(3, episodes_col.count()),
            where={"user_id": uid},
        )
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        episodes = [{"summary": d, **(m or {})} for d, m in zip(docs, metas)]

    # 3. Semantic knowledge từ Chroma
    semantic_hits = []
    if semantic_col.count() > 0:
        res = semantic_col.query(
            query_texts=[query],
            n_results=min(2, semantic_col.count()),
        )
        semantic_hits = res.get("documents", [[]])[0]

    return {
        "user_profile": profile,
        "episodes": episodes,
        "semantic_hits": semantic_hits,
    }


def agent_node(state: MemoryState) -> dict:
    """Bước 2: Inject memory vào System Prompt theo thứ tự ưu tiên & Token Budget."""
    budget = state.get("memory_budget", 1500)
    prompt_sections = ["Bạn là trợ lý AI cá nhân hóa. Trả lời ngắn gọn, đúng trọng tâm bằng tiếng Việt."]

    # Ưu tiên 1: Short-term (tin nhắn gần nhất) — giữ tối đa 6 tin nhắn cuối
    recent_messages = state["messages"][-6:]
    short_term_tokens = sum(estimate_tokens(m.content) for m in recent_messages)
    budget -= short_term_tokens

    # Ưu tiên 2: Long-term facts (User Profile)
    if state["user_profile"] and budget > 0:
        profile_text = "Thông tin người dùng (Long-term):\n" + "\n".join(
            f"- {k}: {v}" for k, v in state["user_profile"].items()
        )
        cost = estimate_tokens(profile_text)
        if cost <= budget:
            prompt_sections.append(profile_text)
            budget -= cost

    # Ưu tiên 3: Relevant episodes
    if state["episodes"] and budget > 0:
        ep_text = "Ký ức tương tác trước đây (Episodic):\n" + "\n".join(
            f"- {ep['summary']}" for ep in state["episodes"]
        )
        cost = estimate_tokens(ep_text)
        if cost <= budget:
            prompt_sections.append(ep_text)
            budget -= cost

    # Ưu tiên 4: Semantic knowledge
    if state["semantic_hits"] and budget > 0:
        sem_text = "Kiến thức chuyên môn liên quan (Semantic):\n" + "\n".join(
            f"- {hit}" for hit in state["semantic_hits"]
        )
        cost = estimate_tokens(sem_text)
        if cost <= budget:
            prompt_sections.append(sem_text)
            budget -= cost

    system_msg = SystemMessage(content="\n\n".join(prompt_sections))
    response = llm.invoke([system_msg] + recent_messages)

    return {
        "messages": [response],
        "memory_budget": max(0, budget),
    }


def save_memory(state: MemoryState) -> dict:
    """Bước 3: Chỉ trích xuất và persist sau khi hoàn thành tác vụ."""
    uid = state["user_id"]
    last_user_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), ""
    )
    last_ai_msg = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, AIMessage)), ""
    )

    extraction_prompt = (
        f"Trích xuất thông tin người dùng (facts) và tóm tắt sự kiện (episode) từ lượt chat sau:\n"
        f"User: {last_user_msg}\n"
        f"Assistant: {last_ai_msg}"
    )
    extracted: ExtractedMemory = extractor_llm.invoke(extraction_prompt)

    # Lưu Long-term facts vào Redis kèm TTL 30 ngày
    if extracted.facts:
        mapping = {item.key: item.value for item in extracted.facts}
        redis_client.hset(f"user:{uid}:profile", mapping=mapping)
        redis_client.expire(f"user:{uid}:profile", 30 * 24 * 3600)
        print(f"  [Save -> Redis] Facts mới: {mapping}")

    # Lưu Episode vào Chroma
    if extracted.episode_summary:
        episodes_col.add(
            ids=[str(uuid.uuid4())],
            documents=[extracted.episode_summary],
            metadatas=[{"user_id": uid}],
        )
        print(f"  [Save -> Chroma] Episode mới: {extracted.episode_summary}")

    return {}


# ==========================================
# 4. XÂY DỰNG ĐỒ THỊ (LANGGRAPH)
# ==========================================
builder = StateGraph(MemoryState)
builder.add_node("load_memory", load_memory)
builder.add_node("agent", agent_node)
builder.add_node("save_memory", save_memory)

builder.add_edge(START, "load_memory")
builder.add_edge("load_memory", "agent")
builder.add_edge("agent", "save_memory")
builder.add_edge("save_memory", END)

app = builder.compile()


# ==========================================
# 5. CHẠY DEMO 2 SESSION ĐỘC LẬP
# ==========================================
if __name__ == "__main__":
    USER_ID = "student_01"

    print("\n================ SESSION 1 ================")
    session_1 = app.invoke({
        "user_id": USER_ID,
        "messages": [
            HumanMessage(
                content="Chào bạn, mình tên Nam, mình thích Python và đang học ML. "
                        "Hôm nay mình train model PyTorch nhưng bị lỗi CUDA OOM."
            )
        ],
        "memory_budget": 1500,
    })
    print(f"Agent: {session_1['messages'][-1].content}")

    print("\n================ SESSION 2 (Context mới hoàn toàn) ================")
    # Không truyền lại lịch sử messages của Session 1
    session_2 = app.invoke({
        "user_id": USER_ID,
        "messages": [
            HumanMessage(content="Mình nên sửa lỗi hôm trước bằng ngôn ngữ mình thích như thế nào?")
        ],
        "memory_budget": 1500,
    })
    print(f"Agent: {session_2['messages'][-1].content}")
    print(f"\n[Debug] Budget còn lại sau khi inject: {session_2['memory_budget']} tokens")