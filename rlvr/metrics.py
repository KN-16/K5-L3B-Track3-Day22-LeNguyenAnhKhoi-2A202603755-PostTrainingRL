"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    if c == 0:
        return 0.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_strict_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("Ba dict phải khác rỗng và có cùng tập ID.")

    sorted_ids = sorted(a.keys()) if all(_is_nonempty_str(k) for k in a.keys()) else None
    if sorted_ids is None:
        raise ValueError("Mọi ID phải là str khác rỗng.")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []
    for task_id in sorted_ids:
        va = a[task_id]
        vb = b[task_id]
        fam = families[task_id]
        if not (_is_finite_number(va) and _is_finite_number(vb)):
            raise ValueError(f"Giá trị không hợp lệ tại ID {task_id}.")
        if not _is_nonempty_str(fam):
            raise ValueError(f"Tên họ không hợp lệ tại ID {task_id}.")
        delta = float(va) - float(vb)
        by_family[fam].append(delta)
        all_deltas.append(delta)

    if min(all_deltas) == max(all_deltas):
        const = 0.0 if all_deltas[0] == 0.0 else float(all_deltas[0])
        return const, const, const

    total_n = len(all_deltas)
    point = float(sum(all_deltas) / total_n)
    groups = [by_family[fam] for fam in sorted(by_family.keys())]

    rng = random.Random(seed)
    randrange = rng.randrange
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for group in groups:
            m = len(group)
            for _ in range(m):
                acc += group[randrange(m)]
        boot_means.append(acc / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return point, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def _aggregate_subset(rows: list[dict], pairs: dict[str, list[dict]], k_values: list[int]) -> dict:
    result: dict[str, float] = {}
    num_ids = len(pairs)
    for k in k_values:
        total_pass = 0.0
        for task_rows in pairs.values():
            sampled = [r for r in task_rows if not r["greedy"]]
            c = sum(r["correct"] for r in sampled)
            total_pass += pass_at_k(len(sampled), c, k)
        result[f"pass_at_{k}"] = float(total_pass / num_ids)

    greedy_rows = [r for r in rows if r["greedy"]]
    result["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    total_rows = len(rows)
    result["format_rate"] = float(sum(1 for r in rows if r["formatted"]) / total_rows)
    result["truncation_rate"] = float(sum(1 for r in rows if r["truncated"]) / total_rows)
    result["mean_length"] = float(sum(r["length"] for r in rows) / total_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(k_list, (list, tuple)) or any(not _is_strict_int(k) or k <= 0 for k in k_list):
        raise ValueError("k_list phải là dãy int dương.")
    k_values = list(k_list)
    if len(set(k_values)) != len(k_values):
        raise ValueError("Các giá trị trong k_list phải duy nhất.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not rows:
        return {}

    required_keys = {"checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length"}
    by_ckpt_rows: dict[str, list[dict]] = defaultdict(list)
    by_ckpt_pairs: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict) or not required_keys <= row.keys():
            raise ValueError("Dòng dữ liệu thiếu trường bắt buộc.")
        ckpt = row["checkpoint"]
        fam = row["family"]
        task_id = row["id"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        formatted = row["formatted"]
        truncated = row["truncated"]
        correct = row["correct"]
        length = row["length"]

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (ckpt, task_id)
        if key in pair_family and pair_family[key] != fam:
            raise ValueError(f"Cặp {key} có nhiều hơn một họ bài.")
        pair_family[key] = fam
        if sample_idx in pair_samples[key]:
            raise ValueError(f"Trùng sample_idx={sample_idx} trong cặp {key}.")
        pair_samples[key].add(sample_idx)

        by_ckpt_rows[ckpt].append(row)
        by_ckpt_pairs[ckpt][task_id].append(row)

    max_k = max(k_values) if k_values else 0
    for ckpt, pairs in by_ckpt_pairs.items():
        for task_id, task_rows in pairs.items():
            greedy_count = sum(1 for r in task_rows if r["greedy"])
            sampled_count = len(task_rows) - greedy_count
            if sampled_count < 1 or greedy_count != 1:
                raise ValueError(f"Cặp ({ckpt}, {task_id}) cần ít nhất 1 mẫu thường và đúng 1 greedy.")
            if max_k > sampled_count:
                raise ValueError(f"k={max_k} vượt quá số mẫu thường ({sampled_count}) ở ({ckpt}, {task_id}).")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt_rows.keys()):
        ckpt_rows = by_ckpt_rows[ckpt]
        ckpt_pairs = by_ckpt_pairs[ckpt]
        entry = _aggregate_subset(ckpt_rows, ckpt_pairs, k_values)

        fam_rows: dict[str, list[dict]] = defaultdict(list)
        fam_pairs: dict[str, dict[str, list[dict]]] = defaultdict(dict)
        for task_id, task_rows in ckpt_pairs.items():
            fam = pair_family[(ckpt, task_id)]
            fam_pairs[fam][task_id] = task_rows
            fam_rows[fam].extend(task_rows)

        entry["by_family"] = {
            fam: _aggregate_subset(fam_rows[fam], fam_pairs[fam], k_values)
            for fam in sorted(fam_rows.keys())
        }
        summary[ckpt] = entry

    return summary
