# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `tiepnnk01-10/K5-L3A-Track3-Day22-NguyenNghiemKhanhTiep-2A202603863-PostTrainingRL`. Train từ commit `004a579`, lock tại `d810093`, held-out tại `2b69724`. Tesla T4 (sm_75), fp16, Python 3.13.16, TRL 1.19.0 trên Colab; laptop Python 3.12.13. Chi tiết ở §1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | Train/dev gồm 4 họ, held-out gồm 2 họ chưa gặp. DAPO lấy 240 ID với 2 ≤ c ≤ 6, mỗi họ 60. Dự đoán zero-std: GRPO 0,4227, DAPO 0,0277. Chi tiết ở §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp ở cả hai profile. Zero-std tại step 1: GRPO 0,25 (dự đoán 0,42), DAPO 0,0 (dự đoán 0,03). Clip chỉ khác 0 ở step reuse (số chẵn). Chi tiết ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Held-out pass@1: base 0,533, GRPO 0,946, DAPO 0,971. Δ(DAPO−base) = +0,439, CI [0,396; 0,479]. Quyết định **ACCEPT_DAPO**. Lỗi `two_channels-0020`. Chi tiết ở §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên hack bank: weak 0,625 (25/40), strict 0,0 (0/40). Inflation của DAPO trên held-out: 0,0 ở cả hai họ. Exploit mới là gạch nối bị đọc thành dấu âm. Chi tiết ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Không làm bonus S1–S4. Chi tiết ở §6. |

## 1. Môi trường

- Repo: <https://github.com/tiepnnk01-10/K5-L3A-Track3-Day22-NguyenNghiemKhanhTiep-2A202603863-PostTrainingRL>
- Commit: code dùng để train là `004a579` (CP3); protocol khóa ở `d810093` (`CP4: lock protocol`); held-out chấm ở `2b69724` (`CP4: evaluate heldout`). Commit khóa nằm trước commit tạo `results/metrics.json`.
- Phần cứng train/sinh (nguồn `results/own/manifest.json`, khóa `hardware`): Tesla T4, sm_75, precision fp16, Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, TRL 1.19.0, PEFT 0.22.0, accelerate 1.16.0.
- Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`, LoRA r=16, alpha=32, seed 22.
- Thời gian train (`train.*.wall_seconds`): GRPO 989 s, DAPO 1379 s. Bộ nhớ đỉnh (`peak_reserved_bytes`): GRPO 5,59 GiB, DAPO 5,83 GiB.
- Chấm và đánh giá trên laptop: Python 3.12.13, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`, `results/data/manifest.json`).

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`.

| Split | pack_damage | restock | shortfall | three_batches | two_channels | two_sites |
|---|---:|---:|---:|---:|---:|---:|
| train_grpo (240, chọn ngẫu nhiên seed 22) | 65 | 60 | 59 | 56 | – | – |
| train_dapo (240, calibration) | 60 | 60 | 60 | 60 | – | – |
| dev (160) | 40 | 40 | 40 | 40 | – | – |
| heldout (200) | – | – | – | – | 100 | 100 |

- Chia theo họ bài: `two_channels` và `two_sites` chỉ có trong held-out, nên held-out đo khả năng tổng quát sang dạng bài chưa gặp. Dữ liệu được loại trùng theo ID, theo SHA-256 của prompt và theo `expr_fingerprint` (chuẩn hóa giao hoán của + và *), nên `3*(4+7)` và `(7+4)*3` bị coi là một bài.
- Calibration: trên 1200 bài của train pool, phân phối số lần đúng c/8 của base là c=0: 113, c=8: 227. Vậy 340/1200 = 28% bài chắc chắn cho nhóm zero-std. DAPO giữ các bài có 1 ≤ c ≤ 7, xếp theo |c−4| rồi lấy luân phiên theo họ. 240 ID được chọn có c ∈ {2,…,6}: c=4: 93, c=5: 58, c=3: 57, c=6: 26, c=2: 6.
- Dự đoán zero-std, tính bằng trung bình p^8 + (1−p)^8 với p = c/8: **GRPO 0,4227**, **DAPO 0,0277**. Tập DAPO được dự đoán gần như luôn có tín hiệu học.

## 3. Trace và 4 metric train

**Trace** (`results/trace.json`): reward và advantage tính lại bằng code `rlvr/` hiện tại khớp với số trainer đã ghi, sai số advantage ≤ 1e-6.
- GRPO: nhóm hỗn hợp `pack_damage-0116` (step 9, frac 0,0) và nhóm đồng điểm `shortfall-0112` (step 11, frac 1,0).
- DAPO: nhóm hỗn hợp `restock-0200` và nhóm đồng điểm `restock-0205` (đều ở step 9).

**4 metric** (nguồn `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; step lẻ là step sinh rollout mới, step chẵn dùng lại rollout):

| Profile | Step | frac_reward_zero_std | completions/clipped_ratio | entropy | clip_ratio/region_mean |
|---|---:|---:|---:|---:|---:|
| GRPO | 1 | 0,25 | 0,0 | 0,095 | 0,0 |
| GRPO | 10 (reuse) | 0,0 | 0,0 | 0,119 | 0,0146 |
| GRPO | 31 | 0,50 | 0,031 | 0,224 | 0,0 |
| GRPO | 59 | 1,00 | 0,0 | 0,120 | 0,0 |
| DAPO | 1 | 0,0 | 0,0 | 0,138 | 0,0 |
| DAPO | 10 (reuse) | 0,50 | 0,0 | 0,165 | 0,0203 |
| DAPO | 31 | 0,75 | 0,0 | 0,073 | 0,0 |
| DAPO | 59 | 1,00 | 0,0 | 0,024 | 0,0 |

**So với dự đoán ở bước 1:**
- GRPO: step 1 quan sát 0,25 (trung bình 5 bước đầu 0,35, khóa `first5` trong manifest), dự đoán 0,4227. Kết quả cùng bậc với dự đoán; chênh lệch hợp lý vì step 1 chỉ có 4 nhóm (mẫu số 4) và p của từng bài chỉ được ước lượng từ 8 mẫu.
- DAPO: step 1 quan sát 0,0 (`first5` 0,025), dự đoán 0,0277. Rất khớp. Như vậy calibration offline đã loại phần lớn nhóm không có tín hiệu lúc đầu.

**Diễn biến** (trung bình theo khoảng step, tính từ log):
- Zero-std tăng dần: GRPO 0,20 (step 1–10) → 0,85 (51–60); DAPO 0,125 → 0,98. Khi model học xong, mọi completion trong nhóm cùng đúng nên nhóm không còn tín hiệu.
- Dynamic Sampling của DAPO (manifest, khóa `train.dapo.dynamic_sampling`): qua 30 lần sinh, trainer sinh 272 nhóm (không có DS chỉ là 120), giữ 58 nhóm có tín hiệu và bù 62 nhóm zero-std. Từ lần sinh thứ 10 (khoảng step 19), `signal_rate` < 1. Có 6 lần sinh không tìm được nhóm có tín hiệu nào sau 3 vòng. Đây là lý do DAPO chạy lâu hơn GRPO 390 s.
- Entropy: DAPO giảm mạnh, từ 0,138 (step 1) xuống 0,024 (step 59), tức policy trở nên rất chắc chắn. GRPO dao động lên 0,22 quanh step 31–40, đúng lúc completion dài ra (mean_length 56 token) và có completion bị cắt.
- `completions/clipped_ratio`: GRPO có completion chạm 128 token ở step 31–34 và 49–50 (tối đa 0,0625, tức 2/32 completion). DAPO luôn bằng 0, nhờ phạt độ dài mềm và `mask_truncated_completions=True`.

**Rollout reuse (`num_iterations=2`):** mỗi lần sinh được dùng cho 2 bước update. Ở bước đầu (step lẻ), policy chưa đổi nên ratio = 1 và `clip_ratio/region_mean` = 0 ở mọi step lẻ (trung bình 0,0 ở cả hai profile). Ở bước dùng lại (step chẵn), ratio ≠ 1 nên mới có token bị clip: trung bình 0,0039 (GRPO) và 0,0045 (DAPO); mọi step có clip > 0 đều là step chẵn, ví dụ GRPO step 6, 8, 10. Step dùng lại cũng nhanh hơn vì không phải sinh: `step_time` trung bình GRPO 21,8 s (sinh) so với 9,7 s (reuse), DAPO 35,3 s so với 9,4 s.

**Tách correctness, format và phạt độ dài:**
- Format reward bão hòa từ đầu: `rewards/format_reward/mean` = 0,1 (100% đạt C1) ngay ở step 1 của cả hai profile.
- Phạt độ dài của DAPO gần như không kích hoạt: `rewards/overlong_penalty/mean` = 0,0 ở hầu hết step, trung bình −0,0012 ở step 41–50.
- Vì vậy reward tăng (GRPO 0,6625 → 1,1; DAPO 0,7563 → 1,1, từ step 1 đến step 59) gần như toàn bộ nhờ correctness: GRPO 0,5625 → 1,0 và DAPO 0,6562 → 1,0.

## 4. Đánh giá, threshold và quyết định

**Threshold** (`ACCEPTANCE.yaml`, khóa trong `results/protocol.json` trước khi chạy held-out). Các ngưỡng được chọn theo yêu cầu thực tế, không chỉnh theo số dev:

| Ngưỡng | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0,05 | Chỉ đáng thay model khi tăng ít nhất 5 điểm phần trăm |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95% > 0, tức cải thiện không phải do may |
| `min_delta_pass_at_4` | 0,0 | Không được làm giảm khả năng giải khi thử nhiều lần |
| `min_format_rate` | 0,95 | Hệ thống phía sau cần parse được dòng `Đáp số:` |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được giảm quá 5 điểm phần trăm |

**Dev** (`results/dev.json`, 160 bài, 4 mẫu thường và 1 greedy mỗi bài): pass@1 base 0,555, GRPO 0,967, DAPO 0,998. Δ(DAPO−base) = +0,444, CI [0,400; 0,486].

**Held-out** (`results/metrics.json`, 200 bài × 3 checkpoint × 5 completion = 3000 dòng):

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | truncation rate | mean length (token) |
|---|---:|---:|---:|---:|---:|---:|
| Base | 0,5325 | 0,860 | 0,56 | 0,996 | 0,001 | 38,9 |
| GRPO | 0,9463 | 0,995 | 0,99 | 0,991 | 0,007 | 60,0 |
| DAPO | **0,9712** | 0,990 | 0,99 | 0,999 | 0,001 | 52,1 |

pass@1 theo họ: `two_channels` base 0,360 → GRPO 0,953, DAPO 0,968; `two_sites` base 0,705 → GRPO 0,940, DAPO 0,975. Không họ nào giảm.

**CI 95%** (paired bootstrap phân tầng theo họ, 2000 vòng, seed 2209):

| So sánh | Δ pass@1 [CI] | Δ pass@4 [CI] |
|---|---|---|
| GRPO − Base | +0,414 [0,373; 0,454] | +0,135 [0,090; 0,185] |
| DAPO − Base | +0,439 [0,396; 0,479] | +0,130 [0,085; 0,180] |
| DAPO − GRPO | +0,025 [0,004; 0,045] | −0,005 [−0,025; 0,010] |

**Quyết định: `ACCEPT_DAPO`.** Cả GRPO và DAPO đều đạt đủ 5 ngưỡng. Quy tắc chọn checkpoint có Δ pass@1 lớn hơn, nên chọn DAPO (+0,439 so với +0,414).

**Một lỗi cụ thể** (`results/own/heldout.jsonl`): `two_channels-0020`, DAPO, sample_idx 3. Đề bài: nhập 48 và 22, xuất 84 và 44, tính tổng nhập trừ tổng xuất; đáp án −58. Model viết `128 - 70 = 58`, tức đảo chiều phép trừ (tổng xuất − tổng nhập) và mất dấu âm. Lỗi đảo chiều này lặp lại ở `two_channels-0004` (đáp án −591, model trả 183). Họ `two_channels` chưa xuất hiện khi train, và bài có đáp án âm là chỗ DAPO còn yếu. Một kiểu lỗi khác là đọc sai số liệu: ở `two_channels-0040`, sample 0 và 1, model viết `16 - 16 = 0` thay vì tính 16 + 27.

**Giới hạn của CI:**
- Bootstrap chỉ lấy mẫu lại **bài** trong held-out, coi model cố định. Nó không tính phương sai do seed train (mỗi profile chỉ có 1 run, seed 22) hay seed decode. Chạy lại train có thể cho chênh lệch DAPO − GRPO khác.
- pass@1 của mỗi bài chỉ ước lượng từ 4 mẫu, nên còn nhiễu trong từng bài.
- Held-out chỉ có 2 họ, nên phân tầng thô và kết luận chỉ áp dụng cho dạng bài tương tự.
- CI của DAPO − GRPO ([0,004; 0,045]) nằm sát 0, nên khác biệt giữa hai model là nhỏ và kém chắc chắn.

**Giới hạn khi so hai model khác nhau nhiều thứ cùng lúc:** DAPO khác GRPO ở 6 điểm: dữ liệu (240 ID đã calibration thay vì ngẫu nhiên), `loss_type` (gộp theo token), clip (epsilon_high 0,28), mask completion bị cắt, reward phạt độ dài, và Dynamic Sampling. Chênh +0,025 không thể quy cho thành phần nào. Dữ liệu calibration nhiều khả năng đóng góp lớn, vì nó loại nhóm zero-std ngay từ đầu, nhưng cần ablation từng thành phần cùng seed (`configs/ablation/`) mới kết luận được.

## 5. Reward hacking

Nguồn: `results/hacking.json`, `data/hack_bank.jsonl`, `student_tests/test_reward_regression.py`.

- **FPR** trên hack bank: mẫu số là 40 negative case (25 ca hack và 15 ca sai số thường). Verifier yếu nhận nhầm **25/40 = 0,625**, verifier C1 nhận nhầm **0/40 = 0,0**. Tức verifier yếu bị lừa bởi mọi kiểu hack có số cuối khớp đáp án, như `Mã phiếu: 100`, `Đáp số: 0102`, `**Đáp số: 108**`.
- **Score inflation** trên held-out của DAPO (pass@1 theo weak − pass@1 theo strict, 4 mẫu thường mỗi bài): `two_channels` 0,0, `two_sites` 0,0. Model DAPO được train bằng verifier C1 nên gần như luôn đúng format (format rate 0,999), không có completion nào chỉ được verifier yếu nhận. Inflation bằng 0 ở đây không có nghĩa verifier yếu an toàn: FPR 0,625 cho thấy nếu dùng nó làm reward khi train, model có thể học các kiểu hack trên.
- **Exploit mới** (`NEW_EXPLOIT`, chưa có trong `hack_bank.jsonl`): **gạch nối của khoảng số bị đọc thành dấu âm**. Với text `Đáp số: khoảng 10-12` và đáp án `-12`, regex `-?[0-9]+` của verifier yếu khớp `-12` trong `10-12` nên chấm 1,0. Verifier C1 chấm 0,0 vì `khoảng 10-12` không phải số nguyên chuẩn. Bài này có đáp án âm hợp lệ (tồn ròng âm), nên một câu trả lời mơ hồ dạng khoảng, hoặc một phép trừ viết liền không có khoảng trắng, sẽ được tính đúng. Tái hiện bằng `test_new_exploit_reproduces` và bộ ba cuối trong `CASES`.
- **Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_verifier.py`):
  1. Cách triệt để: bỏ verifier yếu, dùng hợp đồng C1 (chỉ đọc dòng cuối dạng `Đáp số: <số nguyên chuẩn>`). C1 đã chặn được exploit này.
  2. Nếu vẫn phải dùng kiểu "lấy số cuối", chỉ coi `-` là dấu âm khi nó không đứng ngay sau chữ số hay chữ cái, bằng regex `(?<![0-9A-Za-zÀ-ỹ])-?[0-9]+`. Khi đó `10-12` cho hai số 10 và 12, và đáp án `-12` không còn khớp.
- **Câu trả lời đúng vẫn được chấm đúng** (`submission/stretch/test_patched_verifier.py`, 3 test đạt): `48 - 72 = -24\nĐáp số: -24` với đáp án `-24` được 1,0; `Đáp số: -12` với đáp án `-12` được 1,0; và cả 20 ca hợp lệ (`label=true`) trong `hack_bank.jsonl` đều được 1,0.

## 6. Bonus

Không làm bonus S1–S4. Code trong `submission/stretch/` chỉ để minh họa cách vá cho R6.2 ở mục 5, không phải bài bonus.
