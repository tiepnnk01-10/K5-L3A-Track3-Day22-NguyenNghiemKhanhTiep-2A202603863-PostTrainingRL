# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem §1. |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem §2. |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem §3. |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem §4. |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem §5. |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem §6. |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem §7. |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Xem mục "Khai báo AI". |

## 1. Zero-std với p̂ = 0,95, G = 8

- P(zero-std) = p^G + (1−p)^G = 0,95^8 + 0,05^8 ≈ 0,6634 + 3,9·10⁻¹¹ ≈ **0,663**. Tức khoảng 2/3 số nhóm của một bài "gần như luôn đúng" không có tín hiệu.
- Trong nhóm zero-std, mọi reward bằng nhau nên advantage A_i = (r_i − mean)/(std + eps) = 0 với mọi i. Surrogate loss của mọi token bằng −ratio·0 = 0. Khi beta = 0 thì không có số hạng KL, nên **gradient của nhóm bằng đúng 0**. Nhóm này chỉ tốn chi phí sinh mà không dạy model gì.
- Đối chiếu run GPU (`results/own/*_log.jsonl`): tập GRPO được dự đoán zero-std 0,4227 và quan sát 0,25 ở step 1 (0,35 trung bình 5 bước đầu). Tập DAPO được dự đoán 0,0277 và quan sát 0,0 (0,025). Khi model học dần, p̂ của các bài train tiến về 1 nên zero-std tăng đúng như công thức: GRPO đạt trung bình 0,85 ở step 51–60, DAPO 0,98, và đạt 1,0 ở step 59 của cả hai. Đến lúc đó gradient gần như bằng 0. Dynamic Sampling của DAPO có 6/30 lần sinh không tìm được nhóm có tín hiệu nào sau 3 vòng (`train.dapo.dynamic_sampling` trong manifest).

## 2. Format hay tính đúng?

Điểm tăng chủ yếu nhờ **tính đúng hơn**, không nhờ format. Số liệu tính trên 800 mẫu thường của held-out (`results/own/heldout.jsonl`, chấm bằng `verify_final_line` và `parse_final_line`):

| Checkpoint | Format rate C1 | Accuracy | P(đúng \| đạt C1) |
|---|---:|---:|---:|
| Base | 796/800 = 0,995 | 0,533 | 0,535 |
| GRPO | 791/800 = 0,989 | 0,946 | 0,957 |
| DAPO | 799/800 = 0,999 | 0,971 | 0,973 |

Base đã đạt format gần 100% nhờ prompt few-shot, nên format không có chỗ để tăng. Phần tăng nằm ở P(đúng | đạt C1): +0,42 (GRPO) và +0,44 (DAPO). Trên dev cũng vậy: P(đúng | C1) của base 0,559, GRPO 0,973, DAPO 0,998. Log train cũng cho thấy `rewards/format_reward/mean` = 0,1 (bão hòa) ngay từ step 1, còn `correctness` tăng từ 0,56 lên 1,0.

## 3. Xếp hạng theo pass@1 và pass@4

- pass@1 đo xác suất **một** mẫu đúng, còn pass@4 đo xác suất **ít nhất một trong 4** mẫu đúng. Model có phân phối "phân tán" (entropy cao) có thể sai thường xuyên nhưng hay có ít nhất một mẫu đúng, nên pass@4 cao hơn hẳn pass@1. Model "chắc chắn" (entropy thấp) cho các mẫu gần giống nhau: nếu sai thì sai cả 4, nên pass@4 gần bằng pass@1.
- Run GPU (`results/metrics.json`, held-out): xếp theo pass@1 thì **DAPO 0,971 > GRPO 0,946**, nhưng xếp theo pass@4 thì **GRPO 0,995 > DAPO 0,990**, tức thứ hạng bị đảo. Entropy cuối train của DAPO thấp hơn GRPO: trung bình 5 bước cuối 0,030 so với 0,066 (`last5` trong manifest), và DAPO xuống 0,024 ở step 59. Khoảng cách pass@4 − pass@1 cũng cho thấy điều này: base 0,860 − 0,533 = 0,33 (rất đa dạng), GRPO 0,049, DAPO 0,019. RL làm phân phối "sắc" lại, đổi độ đa dạng lấy độ chính xác của từng mẫu.

## 4. CI DAPO − GRPO và cỡ mẫu

- CI 95% của Δ pass@1 (DAPO − GRPO) trên held-out là [0,0037; 0,045], điểm ước lượng +0,025 (`results/metrics.json`). CI **không chứa 0**, nhưng cận dưới rất sát 0. CI của Δ pass@4 là [−0,025; 0,010], **có chứa 0**.
- Sai số chuẩn xấp xỉ: SE ≈ (0,045 − 0,0037)/(2·1,96) ≈ **0,0105**. Từ đó độ lệch chuẩn của chênh lệch theo từng bài là σ_d ≈ SE·√200 ≈ 0,149. Nếu không ghép cặp và coi mỗi model là Bernoulli với p ≈ 0,5 (trường hợp xấu nhất), SE ≈ √(2·0,25/200) = 0,05, lớn hơn nhiều. Ghép cặp theo bài giúp CI hẹp lại vì hai model cùng đúng hoặc cùng sai trên phần lớn các bài.
- Cỡ mẫu để phát hiện chênh lệch 3 điểm phần trăm với α = 0,05 (hai phía) và power 80%: n ≈ (1,96 + 0,84)² · σ_d² / 0,03². Giả định các bài độc lập, σ_d trên tập mới bằng σ_d đo ở đây, và cùng hai checkpoint, cùng decode.
  - Với σ_d = 0,149: n ≈ 7,84 · 0,0222 / 0,0009 ≈ **194 bài**.
  - Với giả định thận trọng σ_d = 0,5 (hai model bất đồng nhiều, p ≈ 0,5): n ≈ 7,84 · 0,25 / 0,0009 ≈ **2178 bài**.
  - Ngoài ra còn phương sai giữa các seed train, mà một run không đo được. Muốn kết luận về *thuật toán* chứ không chỉ về *checkpoint* thì cần thêm nhiều seed.

## 5. Kết luận được đến đâu khi nhiều thứ cùng đổi?

- Chỉ kết luận được: **với cấu hình này, seed 22 và một run, gói DAPO (dữ liệu calibration + gộp loss theo token + Clip-Higher + mask cắt + phạt độ dài + Dynamic Sampling) cho checkpoint có pass@1 held-out cao hơn gói GRPO khoảng 2,5 điểm phần trăm**, và cả hai đều tốt hơn base khoảng 41–44 điểm. Không thể nói thành phần nào gây ra phần chênh, và cũng không thể nói DAPO luôn tốt hơn GRPO.
- Đối chứng kế tiếp trên dev: chạy ablation một biến một lần, cùng seed 22, so với GRPO bằng paired bootstrap trên dev.
  1. Thí nghiệm đầu tiên: GRPO + `offline_sampling` (chỉ thay dữ liệu train bằng 240 ID calibration, `configs/ablation/offline_sampling.yaml`). Dữ liệu là nghi phạm lớn nhất, vì zero-std ở step 1 giảm từ 0,25 xuống 0,0.
  2. Sau đó lần lượt `clip_higher`, `token_loss`, `overlong`, `online_sampling`. Mỗi cấu hình ghi số nhóm bị bỏ và nhóm được bù.
  3. Lặp lại với ít nhất 3 seed để tách hiệu ứng thật khỏi nhiễu giữa các run.
  4. Chỉ đưa cấu hình thắng lên held-out một lần, sau khi đã lock protocol.

## 6. Nếu train bằng verifier yếu

- **Metric báo động:**
  1. Khoảng cách giữa reward train (chấm bằng verifier yếu) và accuracy chấm lại bằng C1 trên cùng rollout hoặc trên dev. Khoảng cách này tăng dần là dấu hiệu rõ nhất.
  2. FPR trên hack bank (verifier yếu 0,625 so với C1 0,0, `results/hacking.json`).
  3. `inflation_by_family` > 0 trên held-out.
  4. Format rate C1 giảm và completion xuất hiện mẫu lạ: số cuối dòng, nhãn sai, `Mã phiếu:`, khoảng số `10-12`.
  5. Độ dài hoặc `completions/clipped_ratio` thay đổi bất thường, và entropy sụp nhanh về một template.
- **Vì sao reward train tăng chưa đủ:** reward train do chính verifier đang bị tối ưu chấm, nên model có thể tăng reward bằng cách khai thác lỗ hổng của verifier thay vì giải đúng (định luật Goodhart). Thêm nữa, reward train được đo trên dữ liệu train, không phải trên họ bài chưa gặp. Chỉ có đánh giá bằng verifier chặt, trên dev/held-out tách biệt, với protocol chốt trước, mới cho biết năng lực thật. Ở run này, verifier train là C1 nên inflation đo được bằng 0.

## 7. Chọn RLVR, SFT hay DPO

| Phương pháp | Khi nào chọn | Tín hiệu thu được | Ví dụ tác vụ |
|---|---|---|---|
| RLVR | Đáp án kiểm chứng tự động được, và model base đã đúng một phần (pass rate không quá gần 0 hay 1, để nhóm có tín hiệu) | Reward 0/1 từ verifier: so số, unit test, so kết quả truy vấn | Tính tồn kho ròng như bài này, đối soát công nợ, sinh SQL có thể chạy và so kết quả, code có test |
| SFT | Có sẵn lời giải hoặc demo chuẩn; cần dạy format hoặc phong cách mới; model base quá yếu (pass rate ≈ 0 nên RL không có tín hiệu) | Cặp (prompt, câu trả lời mẫu) do chuyên gia viết hoặc lọc từ log | Viết phiếu xuất kho theo mẫu công ty, trích xuất trường từ hóa đơn sang JSON cố định |
| DPO | Không có verifier tự động, chỉ có đánh giá tương đối "A tốt hơn B" | Cặp ưu tiên (chosen, rejected) từ người chấm hoặc từ phản hồi người dùng | Văn phong trả lời chăm sóc khách hàng, tóm tắt báo cáo tồn kho cho quản lý, mức độ lịch sự |

Thứ tự thường gặp: SFT để model nắm format, sau đó RLVR nếu có verifier, hoặc DPO nếu chỉ có đánh giá ưu tiên.

## Khai báo AI

- **Công cụ:** Claude Code (Anthropic), chạy trong VS Code.
- **Đã dùng vào:**
  - Đọc đề, tài liệu (README, GUIDE, RUBRIC) và giải thích các bước chạy trên Colab.
  - Viết code các hàm `TODO` trong `rlvr/` (data, verifiers, rewards, objectives, profiles, dynamic_sampling, metrics, hacking).
  - Viết negative case, `NEW_EXPLOIT` và bản vá minh họa trong `submission/stretch/`.
  - Tổng hợp số liệu từ log và kết quả, soạn nháp REPORT và REFLECTION.
- **Cách kiểm lại:**
  - Chạy `python run.py check CP0` đến `CP5`, kể cả `--with-own`.
  - Đối chiếu reward và advantage bằng `trace` trên rollout mock và trên run GPU thật.
  - Chạy `check-run` và `submit-check`.
  - Đối chiếu từng số trong báo cáo với `results/*.json` và `results/own/*.jsonl`.
  - Đọc lại code và kết quả để tự giải thích được.
- Train trên GPU (Colab T4), chọn chạy và tải kết quả do học viên tự làm. Mọi số liệu lấy từ run thật, không bịa.
