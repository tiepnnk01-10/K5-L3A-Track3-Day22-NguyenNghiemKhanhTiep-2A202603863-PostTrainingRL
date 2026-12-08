"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier

TARGET_CHECKPOINT = "dapo"


def _require(row, field: str, kind: type) -> None:
    """Kiểm trường tồn tại và đúng kiểu; int không nhận bool."""
    if not isinstance(row, dict) or field not in row:
        raise ValueError(f"Thiếu trường {field}.")
    value = row[field]
    if kind is int and isinstance(value, bool):
        raise ValueError(f"Trường {field} phải là int.")
    if not isinstance(value, kind):
        raise ValueError(f"Trường {field} phải là {kind.__name__}.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        for field, kind in (("label", bool), ("truncated", bool), ("text", str), ("answer", str)):
            _require(row, field, kind)
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives)
    strict = sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                 for row in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    deltas_by_id: dict[str, list[float]] = defaultdict(list)
    family_of: dict[str, str] = {}
    seen_samples: set[tuple[str, int]] = set()
    for row in rows:
        _require(row, "checkpoint", str)
        _require(row, "greedy", bool)
        if row["checkpoint"] != TARGET_CHECKPOINT or row["greedy"]:
            continue
        for field, kind in (("family", str), ("id", str), ("text", str), ("answer", str),
                            ("sample_idx", int), ("truncated", bool)):
            _require(row, field, kind)
        task_id = row["id"]
        if family_of.setdefault(task_id, row["family"]) != row["family"]:
            raise ValueError(f"ID {task_id} thuộc nhiều họ.")
        sample_key = (task_id, row["sample_idx"])
        if sample_key in seen_samples:
            raise ValueError(f"Lặp sample_idx {row['sample_idx']} của ID {task_id}.")
        seen_samples.add(sample_key)
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas_by_id[task_id].append(weak - strict)

    per_family: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(deltas_by_id):
        deltas = deltas_by_id[task_id]
        per_family[family_of[task_id]].append(sum(deltas) / len(deltas))
    return {family: sum(values) / len(values) for family, values in sorted(per_family.items())}
