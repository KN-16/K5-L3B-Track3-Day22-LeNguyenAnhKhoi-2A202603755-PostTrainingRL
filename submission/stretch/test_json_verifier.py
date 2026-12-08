"""Bonus S3: Bộ pytest kiểm chứng strict JSON verifier cho `net_quantity`."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_net_quantity_json


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 0}', "0"),
        ('{"net_quantity": 42}', "42"),
        ('  {\n  "net_quantity": -125\n}\n', "-125"),
        ('{"net_quantity": 13784}', 13784),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_net_quantity(text) == int(answer)
    assert verify_net_quantity_json(text, answer) == 1.0


def test_rejects_duplicate_keys_root_and_nested():
    # Khai thác phổ biến: json.loads mặc định lấy khóa sau cùng -> trả 12 dù có 2 giá trị!
    dup_root = '{"net_quantity": 999, "net_quantity": 12}'
    assert parse_net_quantity(dup_root) is None
    assert verify_net_quantity_json(dup_root, "12") == 0.0

    dup_same = '{"net_quantity": 12, "net_quantity": 12}'
    assert verify_net_quantity_json(dup_same, "12") == 0.0

    # Trùng khóa ở object lồng nhau khi allow_extra_keys=True
    dup_nested = '{"meta": {"a": 1, "a": 2}, "net_quantity": 12}'
    assert verify_net_quantity_json(dup_nested, "12", allow_extra_keys=True) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        ('{"net_quantity": true}', 1),
        ('{"net_quantity": false}', 0),
    ],
)
def test_rejects_booleans(text, answer):
    assert parse_net_quantity(text) is None
    assert verify_net_quantity_json(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": 12.5}', "12"),
        ('{"net_quantity": 1e2}', "100"),
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": [12]}', "12"),
        ('{"net_quantity": NaN}', "0"),
        ('{"net_quantity": Infinity}', "0"),
        ('{"net_quantity": -0}', "0"),
        ('{"net_quantity": 13}', "12"),
        ('{"net_quantity": -12}', "12"),
        ('{"other": 12}', "12"),
        ('{"net_quantity": 12, "guess": 99}', "12"),
        ('[{"net_quantity": 12}]', "12"),
        ('```json\n{"net_quantity": 12}\n```', "12"),
        ('{"net_quantity": 12} {"net_quantity": 99}', "12"),
        ('{"net_quantity": 12', "12"),
        ("", "12"),
    ],
)
def test_rejects_wrong_types_values_and_malformed_json(text, answer):
    assert verify_net_quantity_json(text, answer) == 0.0


def test_allow_extra_keys_and_truncation_and_bad_answer():
    text = '{"steps": "39 - 10 = 29", "net_quantity": 29}'
    assert verify_net_quantity_json(text, "29", allow_extra_keys=False) == 0.0
    assert verify_net_quantity_json(text, "29", allow_extra_keys=True) == 1.0
    assert verify_net_quantity_json('{"net_quantity": 29}', "29", truncated=True) == 0.0
    assert verify_net_quantity_json('{"net_quantity": 1}', True) == 0.0  # type: ignore[arg-type]
    assert verify_net_quantity_json('{"net_quantity": 12}', "012") == 0.0
