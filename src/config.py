"""CHO SẴN — không cần sửa, không tính điểm.

Đọc `.env` / biến môi trường và trả về `LabConfig`. Mặc định chạy offline; live mode chỉ bật
khi đặt `LLM_PROVIDER` và provider có đủ credentials. Có thể chỉnh ngưỡng compact qua
`COMPACT_THRESHOLD_TOKENS` / `COMPACT_KEEP_MESSAGES`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from model_provider import DEFAULT_MODELS, ProviderConfig, normalize_provider

# Biến môi trường chứa API key / base URL cho từng provider.
_API_KEY_ENV = {
    "openai": ("OPENAI_API_KEY",),
    "custom": ("CUSTOM_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "ollama": (),
    "openrouter": ("OPENROUTER_API_KEY",),
}
_BASE_URL_ENV = {
    "openai": ("OPENAI_BASE_URL",),
    "custom": ("CUSTOM_BASE_URL",),
    "gemini": (),
    "anthropic": ("ANTHROPIC_BASE_URL",),
    "ollama": ("OLLAMA_BASE_URL",),
    "openrouter": ("OPENROUTER_BASE_URL",),
}

DEFAULT_COMPACT_THRESHOLD_TOKENS = 600
DEFAULT_COMPACT_KEEP_MESSAGES = 4
DEFAULT_CONFIDENCE_THRESHOLD = 0.7


@dataclass
class LabConfig:
    """Cấu hình chung của lab: đường dẫn, compact memory, provider model chính + judge."""

    base_dir: Path
    data_dir: Path
    state_dir: Path
    compact_threshold_tokens: int
    compact_keep_messages: int
    model: ProviderConfig
    judge_model: ProviderConfig
    # True khi người dùng chủ động bật LLM thật qua `.env` và có đủ credentials.
    live_mode: bool = False
    # Bonus: chỉ ghi fact vào User.md khi confidence >= ngưỡng này.
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD


def _first_env(names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value.strip()
    return None


def _load_dotenv(path: Path) -> None:
    """Nạp `.env` nếu có. Dùng python-dotenv khi đã cài, nếu không thì parse đơn giản."""

    if not path.exists():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(path, override=False)
        return
    except ImportError:
        pass
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _provider_from_env(prefix: str, fallback_provider: str, fallback_model: str | None) -> ProviderConfig:
    provider = normalize_provider(os.getenv(f"{prefix}_PROVIDER") or fallback_provider)
    model_name = os.getenv(f"{prefix}_MODEL") or fallback_model or DEFAULT_MODELS[provider]
    temperature = float(os.getenv(f"{prefix}_TEMPERATURE", "0"))
    return ProviderConfig(
        provider=provider,
        model_name=model_name,
        temperature=temperature,
        api_key=_first_env(_API_KEY_ENV[provider]),
        base_url=_first_env(_BASE_URL_ENV[provider]),
    )


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def load_config(base_dir: Path | None = None) -> LabConfig:
    """Đọc `.env` + biến môi trường và trả về LabConfig hoàn chỉnh.

    Biến môi trường hỗ trợ:
    - LLM_PROVIDER / LLM_MODEL / LLM_TEMPERATURE
    - JUDGE_PROVIDER / JUDGE_MODEL / JUDGE_TEMPERATURE (mặc định = model chính)
    - OPENAI_API_KEY, OPENAI_BASE_URL
    - GEMINI_API_KEY (hoặc GOOGLE_API_KEY)
    - ANTHROPIC_API_KEY
    - OLLAMA_BASE_URL
    - OPENROUTER_API_KEY
    - CUSTOM_BASE_URL / CUSTOM_API_KEY
    - COMPACT_THRESHOLD_TOKENS / COMPACT_KEEP_MESSAGES / PROFILE_CONFIDENCE_THRESHOLD
    - LAB_STATE_DIR (mặc định `<repo>/state`)
    - LAB_FORCE_OFFLINE=1 để luôn chạy offline

    Live mode chỉ bật khi `LLM_PROVIDER` được đặt tường minh và provider có credentials,
    để benchmark/test luôn chạy được offline mà không cần API key.
    """

    root = (base_dir or Path(__file__).resolve().parent.parent).resolve()
    _load_dotenv(root / ".env")

    state_dir = Path(os.getenv("LAB_STATE_DIR") or (root / "state")).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)

    model = _provider_from_env("LLM", "openai", None)
    judge_model = _provider_from_env(
        "JUDGE",
        model.provider,
        model.model_name if not os.getenv("JUDGE_PROVIDER") else None,
    )

    live_mode = (
        bool(os.getenv("LLM_PROVIDER"))
        and not _truthy(os.getenv("LAB_FORCE_OFFLINE"))
        and model.has_credentials
    )

    return LabConfig(
        base_dir=root,
        data_dir=root / "data",
        state_dir=state_dir,
        compact_threshold_tokens=int(os.getenv("COMPACT_THRESHOLD_TOKENS", DEFAULT_COMPACT_THRESHOLD_TOKENS)),
        compact_keep_messages=int(os.getenv("COMPACT_KEEP_MESSAGES", DEFAULT_COMPACT_KEEP_MESSAGES)),
        model=model,
        judge_model=judge_model,
        live_mode=live_mode,
        confidence_threshold=float(os.getenv("PROFILE_CONFIDENCE_THRESHOLD", DEFAULT_CONFIDENCE_THRESHOLD)),
    )
