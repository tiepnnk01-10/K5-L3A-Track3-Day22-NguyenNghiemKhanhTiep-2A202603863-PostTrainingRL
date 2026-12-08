"""Minh họa cách vá verifier yếu trước exploit gạch nối (REPORT mục 5).

Không sửa rlvr/verifiers.py vì tệp đã bị khóa trong protocol. Bản vá chỉ coi
dấu trừ là dấu âm khi nó không đứng ngay sau một chữ số hoặc chữ cái, nên
'10-12' cho hai số 10 và 12, còn '= -24' hay 'Đáp số: -24' vẫn đọc được -24.
"""

import re

SIGNED_INT = re.compile(r"(?<![0-9A-Za-zÀ-ỹ])-?[0-9]+")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = SIGNED_INT.findall(text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
