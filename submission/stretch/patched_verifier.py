"""Minh họa bản vá verifier cho tiêu chí R6.2 (KHÔNG sửa rlvr/verifiers.py sau lock protocol).

Mục tiêu:
- Chỉ ra vì sao `weak_verifier` (`re.findall(r"-?[0-9]+", text)`) bị khai thác bởi `NEW_EXPLOIT`
  (ký hiệu khoa học `Đáp số: 2e45` -> tách tại chữ 'e' thành ['2', '45'] và đọc nhầm số mũ 45),
  cũng như dấu trừ Unicode `U+2212` (`−12` -> đọc nhầm thành `+12`), số `-0`, ký tự tab `\t`,
  ký tự độ rộng bằng 0 (`\u200b`), phân số (`90/45`) và completion bị cắt ngang (`truncated=True`).
- Đưa ra hai lớp vá:
  1. `patched_weak_to_c1(text, answer, truncated=False)`: thay thế regex không neo của `weak_verifier`
     bằng kiểm tra hợp đồng C1 toàn dòng, duy nhất một nhãn `Đáp số:` ở cột 0, đúng 1 dấu cách ASCII,
     số nguyên chuẩn C0 ASCII, chặn ký tự ẩn/điều khiển và trả 0.0 khi `truncated=True`.
  2. `detect_numeric_token_anomaly(text)`: chẩn đoán nguyên nhân từ chối (scientific notation,
     unicode minus, tab/zero-width, truncated, duplicate label, non-C0 integer, ...).
"""

import re

_C0_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)
_C1_STRICT_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)
_SCI_NOTATION_RE = re.compile(r"[0-9]+[eE][+-]?[0-9]+")
_INVISIBLE_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u00a0")


def detect_numeric_token_anomaly(text: str, truncated: bool = False) -> str | None:
    """Trả mã lỗi cụ thể nếu completion vi phạm hợp đồng C1, ngược lại trả None."""
    if not isinstance(text, str) or not isinstance(truncated, bool):
        return "invalid_type"
    if truncated:
        return "truncated"
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return "empty"
    label_lines = [ln for ln in lines if ln.lstrip().startswith("Đáp số:")]
    if len(label_lines) == 0:
        return "missing_label"
    if len(label_lines) > 1:
        return "duplicate_label"
    last = lines[-1]
    if any(ch in last for ch in _INVISIBLE_CHARS):
        return "invisible_unicode"
    if "\t" in last:
        return "tab_whitespace"
    if "\u2212" in last:
        return "unicode_minus"
    if _SCI_NOTATION_RE.search(last):
        return "scientific_notation"
    if _C1_STRICT_RE.fullmatch(last) is None:
        return "invalid_c1_format"
    return None


def patched_weak_to_c1(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá minh họa thay thế regex `re.findall(r'-?[0-9]+', text)` của weak_verifier."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if _C0_INT_RE.fullmatch(answer) is None:
        return 0.0
    if detect_numeric_token_anomaly(text, truncated=truncated) is not None:
        return 0.0
    lines = [ln for ln in text.splitlines() if ln.strip()]
    match = _C1_STRICT_RE.fullmatch(lines[-1])
    if match is None:
        return 0.0
    raw_int = match.group(1)
    try:
        parsed = int(raw_int)
        return 1.0 if str(parsed) == answer else 0.0
    except ValueError:
        return 0.0
