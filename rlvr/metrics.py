"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random

# Phân vị 2.5% và 97.5% viết dạng phân số nguyên để ceil(p * iters) không lệch do float.
QUANTILES = ((25, 1000), (975, 1000))


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_name(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def _validate_bootstrap(a, b, families, iters, seed) -> None:
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("Ba dict phải có cùng tập ID và không rỗng.")
    if not all(_is_name(task_id) for task_id in a):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_number(a[key]) and _is_number(b[key]) for key in a):
        raise ValueError("a và b chỉ chứa số hữu hạn.")
    if not all(_is_name(family) for family in families.values()):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")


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
    _validate_bootstrap(a, b, families, iters, seed)
    strata: dict[str, list[float]] = defaultdict(list)
    for task_id in sorted(a):
        strata[families[task_id]].append(a[task_id] - b[task_id])
    ordered = [strata[family] for family in sorted(strata)]
    point = _mean(delta for deltas in ordered for delta in deltas)

    rng = random.Random(seed)
    round_means = []
    for _ in range(iters):
        drawn = [deltas[rng.randrange(len(deltas))] for deltas in ordered for _ in deltas]
        round_means.append(_mean(drawn))
    round_means.sort()
    lo, hi = (round_means[-(-num * iters // den) - 1] for num, den in QUANTILES)
    return point, lo, hi


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict.")
    if not all(_is_name(row.get(key)) for key in ("checkpoint", "family", "id")):
        raise ValueError("checkpoint, family, id phải là str khác rỗng.")
    if not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated")):
        raise ValueError("greedy, formatted, truncated phải là bool.")
    if not _is_int(row.get("sample_idx")) or row["sample_idx"] < 0:
        raise ValueError("sample_idx phải là int không âm.")
    if not _is_int(row.get("correct")) or row["correct"] not in (0, 1):
        raise ValueError("correct phải là int 0 hoặc 1.")
    if not _is_int(row.get("length")) or row["length"] < 0:
        raise ValueError("length phải là int không âm.")


def _group_pairs(rows) -> dict[tuple[str, str], list[dict]]:
    """Gom dòng theo (checkpoint, id) và kiểm ràng buộc của từng cặp."""
    pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        _validate_row(row)
        pairs[row["checkpoint"], row["id"]].append(row)
    for key, group in pairs.items():
        if len({row["family"] for row in group}) != 1:
            raise ValueError(f"Cặp {key} có nhiều họ.")
        if len({row["sample_idx"] for row in group}) != len(group):
            raise ValueError(f"Cặp {key} trùng sample_idx.")
        greedy = sum(row["greedy"] for row in group)
        if greedy != 1 or len(group) - greedy < 1:
            raise ValueError(f"Cặp {key} cần đúng một greedy và ít nhất một mẫu thường.")
    return pairs


def _validate_k_list(k_list, pairs) -> tuple[int, ...]:
    try:
        ks = tuple(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là dãy int.") from error
    if not ks or not all(_is_int(k) and k > 0 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải gồm int dương không trùng.")
    min_samples = min(sum(not row["greedy"] for row in group) for group in pairs.values())
    if max(ks) > min_samples:
        raise ValueError("k vượt quá số mẫu thường của một cặp.")
    return ks


def _scope_metrics(groups: list[list[dict]], ks: tuple[int, ...]) -> dict:
    """Tính các chỉ số cho một tập cặp (một checkpoint hoặc một họ của nó)."""
    rows = [row for group in groups for row in group]
    metrics = {}
    for k in ks:
        metrics[f"pass_at_{k}"] = _mean(
            pass_at_k(sum(not row["greedy"] for row in group),
                      sum(row["correct"] for row in group if not row["greedy"]), k)
            for group in groups)
    metrics["greedy_accuracy"] = _mean(row["correct"] for row in rows if row["greedy"])
    metrics["format_rate"] = _mean(float(row["formatted"]) for row in rows)
    metrics["truncation_rate"] = _mean(float(row["truncated"]) for row in rows)
    metrics["mean_length"] = _mean(row["length"] for row in rows)
    return {key: float(value) for key, value in metrics.items()}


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
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}
    pairs = _group_pairs(rows)
    ks = _validate_k_list(k_list, pairs)
    by_checkpoint: dict[str, dict[str, list[list[dict]]]] = defaultdict(lambda: defaultdict(list))
    for (checkpoint, _), group in sorted(pairs.items()):
        by_checkpoint[checkpoint][group[0]["family"]].append(group)

    summary = {}
    for checkpoint in sorted(by_checkpoint):
        families = by_checkpoint[checkpoint]
        all_groups = [group for family in sorted(families) for group in families[family]]
        summary[checkpoint] = _scope_metrics(all_groups, ks) | {
            "by_family": {family: _scope_metrics(families[family], ks) for family in sorted(families)}
        }
    return summary
