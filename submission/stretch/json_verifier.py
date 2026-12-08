"""Bonus S3: Strict JSON verifier cho trường `net_quantity`.

Chặn:
- Khóa trùng (duplicate keys) ở mọi cấp object thông qua `object_pairs_hook`.
- Kiểu `bool` (`true`/`false`), vì trong Python `isinstance(True, int)` là `True`.
- Số thực (`12.0`, `12.5`, `1e2`), chuỗi (`"12"`), `null`, mảng/object lồng nhau.
- Hằng số ngoài chuẩn JSON (`NaN`, `Infinity`, `-Infinity`).
- Khóa thừa không khai báo khi `allow_extra_keys=False` (mặc định).
- Completion bị cắt ngang (`truncated=True`), chuỗi không phải object JSON, hoặc rác dư sau object.
- Số nguyên `-0` dạng văn bản thô (bảo toàn chuẩn C0 bằng kiểm tra token khi `reject_neg_zero=True`).
"""

import json
import re

_C0_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)
_NEG_ZERO_FIELD_RE = re.compile(r'"net_quantity"\s*:\s*-0(?:\s*[,}])')


class DuplicateKeyError(ValueError):
    """Phát sinh khi JSON chứa khóa lặp lại trong cùng một object."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise DuplicateKeyError(f"Khóa JSON bị trùng: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str):
    raise ValueError(f"Hằng số ngoài chuẩn JSON RFC 8259: {token}")


def parse_net_quantity(
    text: str,
    *,
    allow_extra_keys: bool = False,
    reject_neg_zero: bool = True,
) -> int | None:
    """Phân tích chuỗi JSON chặt và trả về int `net_quantity` hoặc `None` nếu vi phạm."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None

    if not isinstance(payload, dict):
        return None
    if "net_quantity" not in payload:
        return None
    if not allow_extra_keys and set(payload.keys()) != {"net_quantity"}:
        return None

    value = payload["net_quantity"]
    # Quan trọng: bool là subclass của int trong Python -> bắt buộc loại rõ ràng.
    if isinstance(value, bool) or type(value) is not int:
        return None
    if reject_neg_zero and value == 0 and _NEG_ZERO_FIELD_RE.search(stripped):
        return None
    return value


def verify_net_quantity_json(
    text: str,
    answer: str | int,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Chấm 1.0 nếu JSON hợp lệ, không bị cắt và `net_quantity` khớp `answer`; ngược lại 0.0."""
    if not isinstance(text, str) or not isinstance(truncated, bool) or truncated:
        return 0.0
    if isinstance(answer, bool):
        return 0.0
    if isinstance(answer, int):
        expected_str = str(answer)
    elif isinstance(answer, str) and _C0_INT_RE.fullmatch(answer) is not None:
        expected_str = answer
    else:
        return 0.0

    parsed = parse_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if parsed is None:
        return 0.0
    try:
        return 1.0 if str(parsed) == expected_str else 0.0
    except ValueError:
        return 0.0
