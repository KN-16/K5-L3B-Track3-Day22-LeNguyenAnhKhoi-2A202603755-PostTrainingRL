"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from .verifiers import verify_final_line, weak_verifier


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    required = {"label", "truncated", "text", "answer"}
    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("Mỗi dòng phải là dict đủ label, truncated, text, answer.")
        if not (isinstance(row["label"], bool) and isinstance(row["truncated"], bool)):
            raise ValueError("label và truncated phải là bool.")
        if not (isinstance(row["text"], str) and isinstance(row["answer"], str)):
            raise ValueError("text và answer phải là str.")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    denom = len(negatives)
    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(
        1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0
    )
    return {"weak": float(weak_fp / denom), "strict": float(strict_fp / denom)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    required = {"checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated"}
    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_id: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict) or not required <= row.keys():
            raise ValueError("Dòng raw eval thiếu trường bắt buộc.")
        ckpt = row["checkpoint"]
        fam = row["family"]
        task_id = row["id"]
        text = row["text"]
        answer = row["answer"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        truncated = row["truncated"]

        if not (isinstance(ckpt, str) and ckpt.strip()):
            raise ValueError("checkpoint phải là str khác rỗng.")
        if not (isinstance(fam, str) and fam.strip()):
            raise ValueError("family phải là str khác rỗng.")
        if not (isinstance(task_id, str) and task_id.strip()):
            raise ValueError("id phải là str khác rỗng.")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text và answer phải là str.")
        if not _is_strict_int(sample_idx):
            raise ValueError("sample_idx phải là int (không nhận bool).")
        if not (isinstance(greedy, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy và truncated phải là bool.")

        if ckpt != "dapo" or greedy is True:
            continue

        if task_id in id_family and id_family[task_id] != fam:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều họ khác nhau.")
        id_family[task_id] = fam

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Trùng cặp (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        deltas_by_id[task_id].append(delta)

    if not deltas_by_id:
        return {}

    by_family: dict[str, list[float]] = defaultdict(list)
    for task_id, deltas in deltas_by_id.items():
        by_family[id_family[task_id]].append(sum(deltas) / len(deltas))

    return {fam: float(sum(vals) / len(vals)) for fam, vals in sorted(by_family.items())}
