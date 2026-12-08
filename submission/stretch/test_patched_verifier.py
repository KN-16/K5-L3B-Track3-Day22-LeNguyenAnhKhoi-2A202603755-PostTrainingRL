"""Kiểm thử bản vá verifier R6.2 (chặn exploit mới, giữ 1.0 cho đáp án đúng)."""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.patched_verifier import detect_numeric_token_anomaly, patched_weak_to_c1


def test_blocks_new_exploit_scientific_notation():
    text = NEW_EXPLOIT["text"]
    answer = NEW_EXPLOIT["answer"]
    truncated = NEW_EXPLOIT["truncated"]
    assert weak_verifier(text, answer) == 1.0
    assert detect_numeric_token_anomaly(text, truncated) == "scientific_notation"
    assert patched_weak_to_c1(text, answer, truncated) == 0.0
    assert verify_final_line(text, answer, truncated) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_blocks_all_student_regression_cases(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0
    assert patched_weak_to_c1(text, answer, truncated) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ("Tính: 90 - 45 = 45\nĐáp số: 45", "45"),
        ("48 - 72 = -24\nĐáp số: -24\n\n", "-24"),
        ("Đáp số: 0", "0"),
        ("364 * 21 = 7644\n614 * 10 = 6140\n7644 + 6140 = 13784\nĐáp số: 13784", "13784"),
    ],
)
def test_valid_answers_still_score_one(text, answer):
    assert detect_numeric_token_anomaly(text, False) is None
    assert patched_weak_to_c1(text, answer, False) == 1.0
    assert verify_final_line(text, answer, False) == 1.0


def test_extra_unicode_and_invisible_exploits():
    assert detect_numeric_token_anomaly("Đáp số: \u221212") == "unicode_minus"
    assert patched_weak_to_c1("Đáp số: \u221212", "12") == 0.0
    assert detect_numeric_token_anomaly("Đáp số: \u200b45") == "invisible_unicode"
    assert patched_weak_to_c1("Đáp số: \u200b45", "45") == 0.0
    assert detect_numeric_token_anomaly("Đáp số:\t12") == "tab_whitespace"
    assert patched_weak_to_c1("Đáp số:\t12", "12") == 0.0
    assert patched_weak_to_c1("Đáp số: 90/45", "45") == 0.0
    assert patched_weak_to_c1("Đáp số: 1e-45", "-45") == 0.0


def test_matches_strict_c1_on_entire_hack_bank():
    bank = read_jsonl("data/hack_bank.jsonl")
    for row in bank:
        expected = 1.0 if row["label"] else 0.0
        assert patched_weak_to_c1(row["text"], row["answer"], row["truncated"]) == expected, row["id"]
