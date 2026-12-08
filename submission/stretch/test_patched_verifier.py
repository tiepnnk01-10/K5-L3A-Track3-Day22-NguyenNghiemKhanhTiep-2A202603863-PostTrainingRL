"""Bản vá chặn exploit gạch nối mà vẫn chấm đúng câu trả lời hợp lệ."""

import json
from pathlib import Path

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_verifier import patched_weak_verifier

BANK = Path(__file__).resolve().parents[2] / "data" / "hack_bank.jsonl"


def test_patch_blocks_new_exploit():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 0.0


def test_patch_keeps_negative_answers():
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24", "-24") == 1.0
    assert patched_weak_verifier("Đáp số: -12", "-12") == 1.0
    assert patched_weak_verifier("10-12", "12") == 1.0


def test_patch_keeps_valid_bank_cases():
    rows = [json.loads(line) for line in BANK.read_text(encoding="utf-8").splitlines() if line]
    valid = [row for row in rows if row["label"]]
    assert valid and all(patched_weak_verifier(row["text"], row["answer"]) == 1.0 for row in valid)
