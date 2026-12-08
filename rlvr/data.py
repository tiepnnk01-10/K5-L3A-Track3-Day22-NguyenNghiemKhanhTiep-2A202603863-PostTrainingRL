"""Split tasks and calibrate offline group sampling."""

import copy
import json
import math

from rlvr.prompting import prompt_hash

DIGITS = "0123456789"
COMMUTATIVE_OPS = ("+", "*")
SPLIT_NAMES = ("train_pool", "dev", "heldout")
SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
SAMPLES_PER_TASK = 8


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list[tuple[str, str]]:
    """Tách expr thành token ("num", "-12") hoặc ("op", "+"); dấu âm một ngôi gắn vào literal."""
    tokens: list[tuple[str, str]] = []
    i = 0
    while i < len(expr):
        char = expr[i]
        if char.isspace():
            i += 1
            continue
        expects_operand = not tokens or tokens[-1][1] in ("+", "-", "*", "(")
        is_negative_literal = (char == "-" and expects_operand
                               and i + 1 < len(expr) and expr[i + 1] in DIGITS)
        if char in DIGITS or is_negative_literal:
            start = i
            i += 1
            while i < len(expr) and expr[i] in DIGITS:
                i += 1
            tokens.append(("num", expr[start:i]))
            continue
        if char in "+-*()":
            tokens.append(("op", char))
            i += 1
            continue
        raise ValueError(f"Ký tự ngoài miền trong biểu thức: {char!r}")
    return tokens


class _Parser:
    """Recursive-descent parser: expr := term (('+'|'-') term)*, term := factor ('*' factor)*."""

    def __init__(self, tokens: list[tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def parse(self) -> str:
        result = self.expression()
        if self.peek() is not None:
            raise ValueError("Biểu thức thừa token ở cuối.")
        return result

    def expression(self) -> str:
        left = self.term()
        while self.peek() in (("op", "+"), ("op", "-")):
            op = self.tokens[self.pos][1]
            self.pos += 1
            left = _combine(left, op, self.term())
        return left

    def term(self) -> str:
        left = self.factor()
        while self.peek() == ("op", "*"):
            self.pos += 1
            left = _combine(left, "*", self.factor())
        return left

    def factor(self) -> str:
        token = self.peek()
        if token is None:
            raise ValueError("Biểu thức kết thúc sớm.")
        self.pos += 1
        if token[0] == "num":
            return str(int(token[1]))
        if token == ("op", "("):
            inner = self.expression()
            if self.peek() != ("op", ")"):
                raise ValueError("Thiếu dấu đóng ngoặc.")
            self.pos += 1
            return inner
        raise ValueError(f"Token không mong đợi: {token[1]!r}")


def _combine(left: str, op: str, right: str) -> str:
    if op in COMMUTATIVE_OPS and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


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
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    return _Parser(_tokenize(expr)).parse()


def _validate_prompt(prompt) -> None:
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("prompt phải là danh sách message khác rỗng.")
    for message in prompt:
        if (not isinstance(message, dict) or not isinstance(message.get("role"), str)
                or not isinstance(message.get("content"), str)):
            raise ValueError("Mỗi message cần role và content kiểu str.")


def _target_split(row, heldout_families: tuple[str, ...]) -> str:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"Trường {key} phải là str khác rỗng.")
    if not isinstance(row.get("expr"), str):
        raise ValueError("Trường expr phải là str.")
    _validate_prompt(row.get("prompt"))
    split = row.get("split")
    if split not in SPLIT_NAMES:
        raise ValueError(f"Split không hợp lệ: {split!r}")
    if row["family"] in heldout_families:
        return "heldout"
    if split == "heldout":
        raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout.")
    return split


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    heldout_families = tuple(heldout_families)
    annotated = []
    for row in rows:
        split = _target_split(row, heldout_families)
        fingerprint = expr_fingerprint(row["expr"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        annotated.append((row["id"], SPLIT_PRIORITY[split], canonical, split, fingerprint, row))
    annotated.sort(key=lambda item: item[:3])

    result: dict[str, list[dict]] = {name: [] for name in SPLIT_NAMES}
    seen_ids, seen_prompts, seen_fingerprints = set(), set(), set()
    for task_id, _, _, split, fingerprint, row in annotated:
        digest = prompt_hash(row["prompt"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fingerprints:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fingerprints.add(fingerprint)
        result[split].append(copy.deepcopy(row))
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    """Kiểm từng dòng calibration và trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list.")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"Trường {key} phải là str khác rỗng.")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= SAMPLES_PER_TASK:
            raise ValueError(f"c ngoài miền: {row['id']}")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != SAMPLES_PER_TASK):
            raise ValueError(f"n phải bằng {SAMPLES_PER_TASK}: {row['id']}")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def _round_robin(eligible: list[dict], n: int) -> list[str]:
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    positions = dict.fromkeys(families, 0)
    selected: list[str] = []
    while len(selected) < n:
        for family in families:
            if len(selected) == n:
                break
            if positions[family] < len(queues[family]):
                selected.append(queues[family][positions[family]])
                positions[family] += 1
    return selected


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
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= SAMPLES_PER_TASK:
        raise ValueError("Cần 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")
    by_id = _validate_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    return _round_robin(eligible, n)


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int ít nhất 1.")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list.")
    if len(set(ids)) != len(ids):
        raise ValueError("ids có ID lặp.")
    missing = [task_id for task_id in ids if task_id not in by_id]
    if missing:
        raise ValueError(f"Thiếu ID trong passrates: {missing[:3]}")
    if not ids:
        return 0.0
    probs = [zero_std_prob(by_id[task_id]["c"] / SAMPLES_PER_TASK, G) for task_id in ids]
    return sum(probs) / len(probs)
