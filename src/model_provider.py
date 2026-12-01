"""CHO SẴN — không cần sửa, không tính điểm.

Khởi tạo chat model LangChain cho 6 provider (openai, custom, gemini, anthropic, ollama,
openrouter) và helper đọc text/token usage cho live mode. Live mode là phần mở rộng (bonus).
"""

from __future__ import annotations

from dataclasses import dataclass

SUPPORTED_PROVIDERS = ("openai", "custom", "gemini", "anthropic", "ollama", "openrouter")

# Common typos / alternative names -> canonical provider id.
_PROVIDER_ALIASES = {
    "openai": "openai",
    "oai": "openai",
    "gpt": "openai",
    "custom": "custom",
    "openai-compatible": "custom",
    "openai_compatible": "custom",
    "compatible": "custom",
    "vllm": "custom",
    "litellm": "custom",
    "gemini": "gemini",
    "google": "gemini",
    "google-genai": "gemini",
    "google_genai": "gemini",
    "googleai": "gemini",
    "anthropic": "anthropic",
    "anthorpic": "anthropic",
    "antropic": "anthropic",
    "anthropics": "anthropic",
    "claude": "anthropic",
    "ollama": "ollama",
    "olama": "ollama",
    "local": "ollama",
    "openrouter": "openrouter",
    "open-router": "openrouter",
    "open_router": "openrouter",
}

# Model mặc định khi người dùng không đặt LLM_MODEL.
DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "custom": "gpt-4o-mini",
    "gemini": "gemini-3.5-flash-lite",  # gemini-2.x: 2.0 đã tắt, 2.5 chỉ còn cho tài khoản dùng trước 09/2026
    "anthropic": "claude-haiku-4-5",
    "ollama": "llama3.1",
    "openrouter": "openai/gpt-4o-mini",
}

# Provider cần API key mới chạy live được.
PROVIDERS_REQUIRING_KEY = {"openai", "gemini", "anthropic", "openrouter"}

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


@dataclass
class ProviderConfig:
    """Cấu hình provider dùng chung cho cả hai agent và judge model.

    Providers hỗ trợ: openai, custom (OpenAI-compatible base URL), gemini,
    anthropic, ollama, openrouter.
    """

    provider: str
    model_name: str
    temperature: float
    api_key: str | None = None
    base_url: str | None = None

    def __post_init__(self) -> None:
        self.provider = normalize_provider(self.provider)

    @property
    def has_credentials(self) -> bool:
        """True nếu provider đủ thông tin để gọi model thật."""

        if self.provider in PROVIDERS_REQUIRING_KEY:
            return bool(self.api_key)
        if self.provider == "custom":
            return bool(self.base_url)
        return True  # ollama chạy local, không cần key


def normalize_provider(value: str) -> str:
    """Chuẩn hoá tên provider, ví dụ `anthorpic` -> `anthropic`, `google` -> `gemini`."""

    key = (value or "").strip().lower().replace(" ", "")
    if key in _PROVIDER_ALIASES:
        return _PROVIDER_ALIASES[key]
    raise ValueError(
        f"Provider không hỗ trợ: {value!r}. Chọn một trong: {', '.join(SUPPORTED_PROVIDERS)}"
    )


def build_chat_model(config: ProviderConfig):
    """Khởi tạo chat model LangChain cho provider đã chọn.

    Import được thực hiện lazy để chế độ offline (benchmark/test) không cần cài SDK.
    """

    provider = normalize_provider(config.provider)
    common = {"temperature": config.temperature}

    if provider in {"openai", "custom"}:
        from langchain_openai import ChatOpenAI

        if provider == "custom" and not config.base_url:
            raise ValueError("Provider `custom` cần CUSTOM_BASE_URL (OpenAI-compatible endpoint).")
        kwargs = dict(common, model=config.model_name)
        if config.api_key:
            kwargs["api_key"] = config.api_key
        elif provider == "custom":
            kwargs["api_key"] = "not-needed"  # nhiều server self-host không kiểm tra key
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOpenAI(**kwargs)

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs = dict(common, model=config.model_name)
        if config.api_key:
            kwargs["google_api_key"] = config.api_key
        return ChatGoogleGenerativeAI(**kwargs)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        kwargs = dict(common, model=config.model_name)
        if config.api_key:
            kwargs["api_key"] = config.api_key
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatAnthropic(**kwargs)

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        kwargs = dict(common, model=config.model_name)
        if config.base_url:
            kwargs["base_url"] = config.base_url
        return ChatOllama(**kwargs)

    if provider == "openrouter":
        try:
            from langchain_openrouter import ChatOpenRouter

            kwargs = dict(common, model=config.model_name)
            if config.api_key:
                kwargs["api_key"] = config.api_key
            return ChatOpenRouter(**kwargs)
        except ImportError:
            # Fallback: OpenRouter tương thích OpenAI API.
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model=config.model_name,
                temperature=config.temperature,
                api_key=config.api_key,
                base_url=config.base_url or OPENROUTER_BASE_URL,
            )

    raise ValueError(f"Provider không hỗ trợ: {config.provider!r}")


# ---------------------------------------------------------------------------
# Helpers cho live mode: đọc text + token usage từ message LangChain
# ---------------------------------------------------------------------------


def message_text(message) -> str:
    """Lấy text từ AIMessage (content có thể là str hoặc list content blocks)."""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content or "")


def turn_messages(messages: list) -> list:
    """Các message sinh ra trong lượt hiện tại (sau HumanMessage cuối cùng)."""

    for idx in range(len(messages) - 1, -1, -1):
        if getattr(messages[idx], "type", None) == "human":
            return messages[idx + 1 :]
    return list(messages)


def input_tokens_from_usage(messages: list) -> int | None:
    """Tổng input tokens provider báo về cho các lời gọi model trong lượt; None nếu không có."""

    total, seen = 0, False
    for message in messages:
        usage = getattr(message, "usage_metadata", None) or {}
        if "input_tokens" in usage:
            total += int(usage["input_tokens"])
            seen = True
    return total if seen else None
