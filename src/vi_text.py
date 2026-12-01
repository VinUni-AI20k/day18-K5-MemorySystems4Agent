"""CHO SẴN — tiện ích xử lý văn bản tiếng Việt, không tính điểm.

Mục đích: bớt phần regex "thủ công" để các bạn tập trung vào thiết kế memory.
Các quyết định quan trọng vẫn là phần việc của các bạn: fact nào đáng lưu, câu nào là
câu hỏi, khi nào là đính chính, khi nào là nhiễu, độ tin cậy bao nhiêu thì ghi vào User.md.

Ví dụ:
    >>> split_sentences("Mình ở Huế. Còn bạn?")
    ['Mình ở Huế.', 'Còn bạn?']
    >>> find_known_locations("Giờ mình ở Huế chứ không còn ở Đà Nẵng.")
    [('Huế', 11), ('Đà Nẵng', 31)]
"""

from __future__ import annotations

import re
import unicodedata

KNOWN_LOCATIONS = (
    "Hà Nội", "Đà Nẵng", "Huế", "Hồ Chí Minh", "TP.HCM", "TP HCM", "Sài Gòn", "Hải Phòng",
    "Cần Thơ", "Nha Trang", "Đà Lạt", "Vũng Tàu", "Quy Nhơn", "Hội An", "Biên Hòa", "Vinh",
    "Buôn Ma Thuột", "Hạ Long", "Phan Thiết", "Thái Nguyên", "Nam Định", "Bắc Ninh",
    "Singapore", "Bangkok", "Tokyo", "Seoul",
)

_LOCATION_PATTERN = re.compile(
    "(?<!\\w)(" + "|".join(re.escape(x) for x in sorted(KNOWN_LOCATIONS, key=len, reverse=True)) + ")(?!\\w)",
    re.IGNORECASE,
)
_CANONICAL = {unicodedata.normalize("NFC", x).casefold(): x for x in KNOWN_LOCATIONS}


def normalize_text(text: str) -> str:
    """Chuẩn hoá Unicode về NFC và gộp khoảng trắng.

    Tiếng Việt có thể được gõ ở dạng tổ hợp (NFD) khiến so khớp chuỗi thất bại dù nhìn giống nhau.
    """

    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def split_sentences(text: str) -> list[str]:
    """Tách câu theo dấu . ! ? hoặc xuống dòng (không tách số thập phân như `Mach 1.1`)."""

    parts = re.split(r"(?<=[.!?])\s+|\n+", normalize_text(text))
    return [p.strip() for p in parts if p.strip()]


def find_known_locations(text: str) -> list[tuple[str, int]]:
    """Tìm các địa danh có trong `KNOWN_LOCATIONS`, trả về (tên chuẩn, vị trí bắt đầu).

    Hàm chỉ *tìm* địa danh; việc địa danh nào là nơi ở hiện tại do các bạn quyết định.
    """

    text = normalize_text(text)
    return [(_CANONICAL.get(m.group(1).casefold(), m.group(1)), m.start()) for m in _LOCATION_PATTERN.finditer(text)]
