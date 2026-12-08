"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from .prompting import prompt_hash


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_ascii_int(token: str) -> str:
    neg = token.startswith("-")
    digits = token[1:] if neg else token
    stripped = digits.lstrip("0")
    if not stripped:
        return "0"
    return f"-{stripped}" if neg else stripped


def _parse_expr_canonical(expr: str) -> str:
    length = len(expr)
    pos = 0

    def skip_ws():
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def parse_atom() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức thiếu toán hạng.")
        ch = expr[pos]
        if ch == "(":
            pos += 1
            val = parse_add_sub()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu dấu đóng ngoặc ')'.")
            pos += 1
            return val
        start = pos
        if ch == "-":
            if pos + 1 >= length or not ("0" <= expr[pos + 1] <= "9"):
                raise ValueError("Dấu âm phải đứng liền trước literal số nguyên ASCII.")
            pos += 1
        if pos >= length or not ("0" <= expr[pos] <= "9"):
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {pos}.")
        while pos < length and ("0" <= expr[pos] <= "9"):
            pos += 1
        return _normalize_ascii_int(expr[start:pos])

    def parse_mul() -> str:
        nonlocal pos
        left = parse_atom()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                right = parse_atom()
                a, b = (right, left) if right < left else (left, right)
                left = f"({a}*{b})"
            else:
                break
        return left

    def parse_add_sub() -> str:
        nonlocal pos
        left = parse_mul()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_mul()
                if op == "+":
                    a, b = (right, left) if right < left else (left, right)
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    result = parse_add_sub()
    skip_ws()
    if pos != length:
        raise ValueError(f"Phần dư không hợp lệ tại vị trí {pos}.")
    return result


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi phần tử trong passrates phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Trường id phải là chuỗi khác rỗng.")
        if task_id in by_id:
            raise ValueError(f"Trùng id trong passrates: {task_id}")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("Trường family phải là chuỗi khác rỗng.")
        if not _is_strict_int(c) or not (0 <= c <= 8):
            raise ValueError("Trường c phải là int từ 0 đến 8.")
        if "n" in row:
            row_n = row["n"]
            if not _is_strict_int(row_n) or row_n != 8:
                raise ValueError("Trường n của dòng (nếu có) phải là int bằng 8.")
        by_id[task_id] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _parse_expr_canonical(expr)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or any(
        not isinstance(fam, str) or not fam.strip() for fam in heldout_families
    ):
        raise ValueError("heldout_families không hợp lệ.")
    heldout_set = set(heldout_families)
    valid_splits = {"train_pool", "dev", "heldout"}
    split_rank = {"heldout": 0, "dev": 1, "train_pool": 2}

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("id phải là str khác rỗng.")
        if not isinstance(family, str) or not family.strip():
            raise ValueError("family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError("expr phải là str.")
        fp = expr_fingerprint(expr)
        if not isinstance(prompt, list) or not prompt or any(
            not isinstance(m, dict) or not m
            or ("content" in m and not isinstance(m["content"], str))
            or ("role" in m and not isinstance(m["role"], str))
            for m in prompt
        ):
            raise ValueError("prompt phải là danh sách message hợp lệ.")
        if not isinstance(raw_split, str) or raw_split not in valid_splits:
            raise ValueError("split phải thuộc train_pool, dev hoặc heldout.")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in {"train_pool", "dev"}:
                raise ValueError("Họ ngoài heldout_families phải có split train_pool hoặc dev.")
            target_split = raw_split
        try:
            phash = prompt_hash(prompt)
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không thể tuần tự hóa JSON chuẩn.") from exc
        sort_key = (task_id, split_rank[target_split], split_rank[raw_split], canonical_json)
        prepared.append((sort_key, target_split, task_id, phash, fp, row))

    prepared.sort(key=lambda item: item[0])

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    out: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for _, target_split, task_id, phash, fp, row in prepared:
        if task_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
        seen_fps.add(fp)
        out[target_split].append(row)

    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    p_f = float(p)
    if G == 1 or p_f == 0.0 or p_f == 1.0:
        return 1.0
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    _validate_passrates(passrates)

    eligible = [row for row in passrates if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError("Số dòng đủ điều kiện nhỏ hơn n.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, deque[str]] = {}
    for row in eligible:
        fam = row["family"]
        if fam not in buckets:
            buckets[fam] = deque()
        buckets[fam].append(row["id"])

    families = sorted(buckets.keys())
    selected: list[str] = []
    while len(selected) < n:
        for fam in families:
            if buckets[fam]:
                selected.append(buckets[fam].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids phải là list các chuỗi ID.")
    seen_req: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID bị lặp trong ids: {task_id}")
        if task_id not in by_id:
            raise ValueError(f"ID không tồn tại trong passrates: {task_id}")
        seen_req.add(task_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id]["c"] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
