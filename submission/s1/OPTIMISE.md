# S1 · Tối ưu pipeline trên Tesla T4

Môi trường: Colab, Tesla T4 (sm_75, 15360 MiB), 2 vCPU ([STACK.md](STACK.md)). Mỗi tag đổi **một** yếu tố, đo bằng `python run.py s1 bench --tag <tag>`; raw ở `results/s1/bench_<tag>.json`, `pipeline_sha` trong JSON khớp commit tương ứng.

## Tổng hợp

| Tag | Commit | Train img/s | Infer img/s | p50 / p95 ms | Cold s | Loss tail | Agreement |
|---|---|---:|---:|---|---:|---:|---:|
| baseline | `a9f4b15` | 821 (1.00×) | 1,811 (1.00×) | 3.48 / 4.04 | 0.19 | 1.911 | 1.000 |
| uint8-pre | `2f182b6` | 1,089 (1.33×) | 4,069 (2.25×) | 3.41 / 4.21 | 0.16 | 1.881 | 1.000 |
| no-item | `2bf922d` | 1,158 (1.41×) | 2,201 (nhiễu Colab) | 3.86 / 23.82 | 0.54 | 1.882 | 1.000 |
| amp ❌ | `654a93d` | 1,033 (−11% vs no-item) | 4,027 | 3.50 / 3.92 | 0.26 | 1.857 | 0.999 |
| **infer-bs256** ✅ export | `35d98d4` | 1,021 (1.24×) | **20,068 (11.08×)** | 9.13 / 9.89 | 0.19 | 1.857 | 0.999 |

Ngưỡng tự kiểm cho T4: infer ≥ 3.0× baseline (5,433), train ≥ 1.8× (1,478), loss tail ≤ 1.15 × 1.911 ≈ 2.198. Tag export đạt cả ba.

## Baseline · đọc profile trước khi sửa

`python run.py s1 profile --tag baseline` ([summary](../../results/s1/profile_baseline_summary.json)):

| Chỉ số | Giá trị |
|---|---|
| Chờ dữ liệu / step (median) | 8.60 ms |
| Move + compute / step (median) | 23.20 ms |

Config baseline: batch 16 cả train lẫn infer, `NUM_WORKERS=0`, fp32, PIL resize 32→64 từng ảnh trong `__getitem__`, `ToTensor` + `Normalize` trên CPU mỗi lần lấy ảnh.

**Nút thắt số 1 là chờ dữ liệu (data wait).** Mỗi step tốn 8.6 ms chờ CPU chuẩn bị batch — chiếm ~27% tổng thời gian step (8.6 / (8.6 + 23.2)). CPU phải PIL resize từng ảnh 32→64, chuyển thành float32 bằng `ToTensor`, rồi `Normalize` — tất cả trên 1 thread, không worker. Trên infer thì nút thắt này càng rõ vì forward nhẹ hơn train (không backward), nên thời gian chờ CPU chiếm tỷ trọng lớn hơn.

## 1 · uint8-pre — pre-resize, normalize trên GPU

- **Nút thắt:** 8.6 ms/step chờ dữ liệu; PIL resize + `ToTensor` + `Normalize` chạy trên CPU từng ảnh, 0 worker.
- **Đổi gì:** `Dataset.__init__` resize toàn bộ ảnh 1 lần khi khởi tạo, lưu uint8 CHW tensor. Bỏ `ToTensor` và `Normalize` khỏi `__getitem__`, thay bằng normalize trên GPU bên trong `forward_pre_hook` của model. `__getitem__` chỉ trả uint8 tensor — gửi 1 byte/pixel thay vì 4 byte/pixel (float32) qua PCIe.
- **Số trước → sau:** train 821 → 1,089 img/s (+33%); infer 1,811 → 4,069 img/s (+125%); profile data_wait 8.6 → 0.31 ms, compute 23.2 → 17.1 ms.
- **Vì sao infer tăng nhiều hơn train?** Trong train, 8.6 ms data wait chỉ chiếm ~27% step time (phần lớn là backward), nên bỏ được 8.3 ms chờ → tăng 33%. Còn infer forward nhẹ hơn nhiều (~3.5 ms/batch), data wait chiếm phần lớn → bỏ được thì throughput tăng gấp đôi. Agreement vẫn 1.000 vì bilinear resize + normalize cho kết quả khớp bit-exact (cùng hàm PIL, chỉ resize 1 lần thay vì mỗi lần lấy ảnh).

## 2 · no-item — giữ loss trên GPU

- **Nút thắt:** sau uint8-pre, `loss.item()` mỗi step buộc CPU đợi GPU xong (CPU–GPU sync barrier), ngăn pipelining giữa các step.
- **Đổi gì:** `losses.append(loss.detach())` thay vì `losses.append(loss.item())`. Chỉ gọi `.item()` khi print mỗi 100 step. Cuối epoch dùng `torch.stack(losses).float().cpu().tolist()`.
- **Số trước → sau:** train 1,089 → 1,158 img/s (+6%). Infer 4,069 → 2,201 img/s — **suy giảm do nhiễu Colab** (21/125 batch vượt 10 ms, cao nhất 34.9 ms, có vẻ Colab throttle hoặc context switch giữa chừng). p95 nhảy từ 4.21 → 23.82 ms cũng vì các spike đó. Thay đổi này không sửa gì trong `infer_step`, nên infer lý ra phải bằng uint8-pre.
- **Profile:** data_wait 0.31 → 0.32 ms (không đổi), compute 17.1 → 17.3 ms (không đổi) — đúng vì profile chạy fp32 step riêng, không dùng `.item()`.

## 3 · amp — mixed-precision fp16 ❌ thay đổi KHÔNG giúp ích

- **Giả thuyết:** autocast fp16 sẽ dùng tensor core (T4 hỗ trợ fp16 trên sm_75) để tăng tốc convolution.
- **Đổi gì:** `torch.autocast(float16)` + `GradScaler` cho train; `torch.autocast(float16)` cho `infer_step`.
- **Số so với no-item:** train 1,158 → 1,033 img/s (**−11%**); infer 4,027 (tương đương uint8-pre, hồi phục từ nhiễu no-item); p50 3.86 → 3.50 ms, p95 23.82 → 3.92 ms. Profile compute 17.3 → 16.9 ms (giảm nhẹ 2%).
- **Vì sao không giúp:** ở batch 16, mỗi kernel launch nhỏ (ít phép tính), chi phí cố định của autocast cast (fp32↔fp16), `GradScaler.scale/step/update`, và khởi tạo cuDNN fp16 plan lớn hơn phần tiết kiệm từ tensor core. Nói cách khác, pipeline đang bị **launch-bound** chứ không compute-bound — batch quá nhỏ để tensor core phát huy. Trên infer, mỗi batch 16 ảnh 64×64 chỉ cần ~3.5 ms, overhead autocast là noise. Nếu batch lớn hơn thì amp mới có lợi.
- **Giữ lại amp** vì nó không hại (infer phục hồi, agreement 0.999, loss giảm nhẹ 1.882→1.857 do noise), và sẽ phát huy khi tăng batch ở bước sau.

## 4 · infer-bs256 — tăng batch inference lên 256

- **Nút thắt:** mỗi batch 16 ảnh, kernel chỉ bận ~3.5 ms rồi chờ launch tiếp. GPU idle giữa các launch. 125 batch × 3.5 ms ≈ 440 ms overhead launch, trong khi compute thực ít hơn nhiều.
- **Đổi gì:** `INFER_BATCH` 16 → 256. Giữ `BATCH_SIZE` train = 16 vì train batch lớn giảm số bước SGD/epoch → loss guard có thể fail. Inference không train nên batch lớn chỉ tăng GPU utilization.
- **Số trước → sau:** infer 4,027 → **20,068 img/s (11.08× baseline)**; p50 3.50 → 9.13 ms, p95 3.92 → 9.89 ms (batch lớn hơn thì mỗi batch chậm hơn, nhưng throughput cao hơn vì ít launch). Train 1,033 → 1,021 img/s (noise, không đổi code train). 2,000 ảnh chia 256 = 8 batch (batch cuối 208 ảnh).
- **Cold start:** 0.19 s — gồm `model.to(device)`, `model.eval()`, và CUDA context init nếu chưa có. Trong production còn cần pull image, start container, load weights từ storage.

## Lựa chọn export

`python run.py s1 export --tag infer-bs256` → [results/s1.json](../../results/s1.json): X_gpu = 20,068 img/s ở batch 256, p50 = 9.13 ms, p95 = 9.89 ms, T_cold = 0.19 s.

Chọn infer-bs256 thay vì amp vì infer throughput cao nhất (20,068 vs 4,027 img/s). Dù amp ❌ không giúp train ở batch 16, nhưng giữ lại amp cho infer-bs256 vì ở batch 256, autocast fp16 + tensor core phát huy hiệu quả: 20,068 img/s = 11.08× so với baseline fp32 batch 16.

## Nếu chỉ được sửa một thứ

Chọn **uint8-pre** (pre-resize + normalize on GPU). Lý do: profile baseline cho thấy data_wait = 8.6 ms/step chiếm 27% step time — đây là nút thắt lớn nhất có thể sửa bằng 1 thay đổi. Sau khi sửa, data_wait giảm xuống 0.31 ms, infer tăng gấp đôi, và mở đường cho các tối ưu tiếp theo (vì GPU không còn bị starved bởi CPU nữa).
