"""Bonus S4: Ví dụ tính tay kèm unit test cho Dr. GRPO và Sequence-level IS (GSPO)."""

import math
import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_clipped_loss,
    sequence_importance_ratio,
)


def test_dr_grpo_hand_worked_question_difficulty_bias():
    """Ví dụ tính tay 1: Hai nhóm G=4 có độ khó khác nhau.
    - Nhóm A (cân bằng): r = [1, 1, 0, 0] -> mean = 0.5, std mẫu = sqrt(1/3) ≈ 0.57735
      * GRPO (eps=1e-4): |A| = 0.5 / 0.57745 ≈ 0.86588
      * Dr. GRPO:        A   = [+0.5, +0.5, -0.5, -0.5]
    - Nhóm B (khó/dễ lệch): r = [1, 0, 0, 0] -> mean = 0.25, std mẫu = 0.5
      * GRPO (eps=1e-4): A_0 = 0.75 / 0.5001 ≈ +1.49970 (phóng đại ~1.73x so với nhóm A!)
      * Dr. GRPO:        A_0 = +0.75, A_{1..3} = -0.25 (không chia std nên không phóng đại 1/std).
    """
    r_balanced = [1.0, 1.0, 0.0, 0.0]
    r_skewed = [1.0, 0.0, 0.0, 0.0]
    grpo_a, _ = group_advantages(r_balanced, 4, scale="group", eps=1e-4)
    grpo_b, _ = group_advantages(r_skewed, 4, scale="group", eps=1e-4)
    assert grpo_b[0] / grpo_a[0] == pytest.approx((0.75 / 0.5001) / (0.5 / (math.sqrt(1 / 3) + 1e-4)), rel=1e-6)

    dr_a = dr_grpo_advantages(r_balanced, 4)
    dr_b = dr_grpo_advantages(r_skewed, 4)
    assert dr_a == [0.5, 0.5, -0.5, -0.5]
    assert dr_b == [0.75, -0.25, -0.25, -0.25]
    # Khớp với group_advantages(..., scale="none") trong rlvr/objectives.py
    assert dr_b == group_advantages(r_skewed, 4, scale="none")[0]


def test_dr_grpo_hand_worked_length_bias():
    """Ví dụ tính tay 2: So sánh GRPO vs DAPO vs Dr. GRPO trên batch B=2, max_len=4.
    - Completion 1 (ngắn, 1 token đúng): loss = [-1.0], mask = [1]
    - Completion 2 (dài, 3 token sai + 1 pad): loss = [1.0, 1.0, 1.0, 9.0], mask = [1, 1, 1, 0]
    Tính tay:
    - GRPO:     ( (-1)/1 + (1+1+1)/3 ) / 2 = (-1 + 1) / 2 = 0.0   (triệt tiêu hoàn toàn!)
    - DAPO:     (-1 + 1 + 1 + 1) / (1 + 3) = 2 / 4       = 0.5   (mọi token có trọng số 1/4)
    - Dr. GRPO: (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8       = 0.25  (mẫu số hằng số B*max_len = 8)
    """
    tokens = [[-1.0], [1.0, 1.0, 1.0, 9.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == 0.25


def test_sequence_level_importance_sampling_hand_worked():
    """Ví dụ tính tay 3: GSPO / Sequence-level IS với một token ngoại lai.
    - Chuỗi 4 token hợp lệ: ratios = [1.0, 1.0, 1.0, 2.0736], mask = [1, 1, 1, 1], adv = +1.0
      (chú ý 2.0736 = 1.2^4, thêm 1 token pad ratio=99.0 với mask=0 bị bỏ qua).
    - Token-level GRPO (eps=0.2): 3 token không clip (-1.0) + 1 token bị clip (-1.2)
      -> trung bình = (-1 - 1 - 1 - 1.2) / 4 = -1.05.
    - Sequence-level IS: s_i = (1 * 1 * 1 * 1.2^4)^(1/4) = 1.2 (vừa chạm biên trên 1.2)
      -> loss = -min(1.2 * 1, 1.2 * 1) = -1.2.
    - Khi r_4 tăng thành 1.6^4 = 6.5536 -> s_i = 1.6:
      * eps_high = 0.2  -> clip về 1.2  -> loss = -1.2
      * eps_high = 0.28 -> clip về 1.28 -> loss = -1.28
    """
    ratios = [1.0, 1.0, 1.0, 1.2**4, 99.0]
    mask = [1, 1, 1, 1, 0]
    assert sequence_importance_ratio(ratios, mask) == pytest.approx(1.2, abs=1e-12)
    tok_losses = [clipped_token_loss(r, 1.0, 0.2, 0.2) for r in ratios[:4]]
    assert sum(tok_losses) / 4 == pytest.approx(-1.05, abs=1e-12)
    assert sequence_clipped_loss(ratios, mask, adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2, abs=1e-12)

    high_ratios = [1.0, 1.0, 1.0, 1.6**4]
    assert sequence_importance_ratio(high_ratios, [1, 1, 1, 1]) == pytest.approx(1.6, abs=1e-12)
    assert sequence_clipped_loss(high_ratios, [1, 1, 1, 1], adv=1.0, eps_low=0.2, eps_high=0.2) == pytest.approx(-1.2)
    assert sequence_clipped_loss(high_ratios, [1, 1, 1, 1], adv=1.0, eps_low=0.2, eps_high=0.28) == pytest.approx(-1.28)
