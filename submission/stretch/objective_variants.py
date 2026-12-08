"""Bonus S4: Biến thể objective RLVR — Dr. GRPO và Sequence-level Importance Sampling (GSPO).

Cài đặt bằng Python thuần (stdlib) đi kèm ví dụ tính tay từng bước để đối chiếu với:
1. GRPO chuẩn (chia std mẫu nhóm & trung bình theo độ dài từng completion 1/|o_i|).
2. Dr. GRPO (Liu et al., 2025 — "Understanding R1-Zero-Like Training: A Critical Perspective"):
   - Bỏ chia `std(r)` theo nhóm (`scale_rewards="none"`): A_i = r_i - mean(r_group), loại thiên lệch
     độ khó câu hỏi (nhóm quá dễ/quá khó có std nhỏ bị phóng đại gradient trong GRPO).
   - Chuẩn hóa loss theo hằng số `B * max_len` thay vì `1/|o_i|`: loại thiên lệch độ dài khiến GRPO
     ưu ái câu trả lời sai dài hơn (ít bị phạt trên mỗi token) và câu đúng ngắn hơn.
3. Sequence-level Importance Sampling (GSPO — Zheng et al., 2025):
   - Thay ratio từng token r_{i,t} bằng trung bình nhân cấp chuỗi (length-normalized):
       s_i = exp( (1 / |o_i|) * sum_{t: mask=1} log(r_{i,t}) )
   - Clip s_i trong [1 - eps_low, 1 + eps_high] rồi tính surrogate loss trên toàn chuỗi,
     giảm phương sai khi độ dài completion lớn hoặc có một vài token lệch ratio cực đoan.
"""

import math


def dr_grpo_advantages(rewards: list[float], group_size: int) -> list[float]:
    """Advantage không chia std theo nhóm: A_i = r_i - mean(r_group)."""
    if group_size <= 0 or len(rewards) % group_size != 0:
        raise ValueError("Độ dài rewards phải là bội của group_size dương.")
    out: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = rewards[start : start + group_size]
        mean_g = sum(grp) / group_size
        out.extend(float(r - mean_g) for r in grp)
    return out


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int,
) -> float:
    """Gộp loss Dr. GRPO: sum_{i, t: m_{i,t}=1} L_{i,t} / (B * max_len)."""
    if max_len <= 0:
        raise ValueError("max_len phải dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số completion.")
    if not per_token:
        return 0.0
    total = 0.0
    for row_l, row_m in zip(per_token, mask, strict=True):
        if len(row_l) != len(row_m):
            raise ValueError("Lệch độ dài hàng.")
        for loss_val, m in zip(row_l, row_m, strict=True):
            if m not in (0, 1) or isinstance(m, bool):
                raise ValueError("mask chỉ nhận 0 hoặc 1.")
            if m == 1:
                total += float(loss_val)
    return total / (len(per_token) * max_len)


def sequence_importance_ratio(token_ratios: list[float], mask: list[int]) -> float:
    """Tính s_i = exp((1/|o_i|) * sum_{t: m_t=1} log(r_t)) — trung bình nhân cấp chuỗi."""
    if len(token_ratios) != len(mask):
        raise ValueError("token_ratios và mask phải cùng độ dài.")
    kept = [float(r) for r, m in zip(token_ratios, mask, strict=True) if m == 1]
    if not kept:
        return 1.0
    if any(r <= 0.0 or not math.isfinite(r) for r in kept):
        raise ValueError("Mọi token ratio có mask=1 phải dương hữu hạn.")
    return math.exp(sum(math.log(r) for r in kept) / len(kept))


def sequence_clipped_loss(
    token_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """Surrogate loss cấp chuỗi: -min(s_i * A_i, clamp(s_i, 1-eps_low, 1+eps_high) * A_i)."""
    hi = eps_low if eps_high is None else eps_high
    s_i = sequence_importance_ratio(token_ratios, mask)
    clipped = min(max(s_i, 1.0 - eps_low), 1.0 + hi)
    val = -min(s_i * adv, clipped * adv)
    return 0.0 if val == 0.0 else float(val)
