# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- Họ và tên: Phạm Đức Vinh
- MSSV: 2A202603849
- Lớp: K5-L3L4
- Email: 26ai.vinhpd@vinuni.edu.vn
- Link repo: https://github.com/vindpd203/K5-L3L4-Track2-DAY17-PhamDucVinh-2A202603849-GPU-Platform
- Ngày học Day17: 2026-12-01
- Môi trường S1: Google Colab (Tesla T4, 15 GB VRAM); S2: laptop Windows 10, AMD64, 12 lõi CPU, Quadro P1000 (không dùng GPU cho S2)
- Nguồn S1: số đo GPU của mình trên Colab Tesla T4; không dùng fixture

## 2. Tóm tắt cách làm

**S1:** Profile baseline trên Colab Tesla T4, thấy data wait (8.6 ms) chiếm gần nửa thời gian mỗi step. Lần lượt tối ưu: (1) uint8-pre — resize + normalize trước, chuyển lên GPU → giảm data wait từ 8.6 ms xuống 0.31 ms; (2) no-item — giữ loss trên GPU, bỏ `.item()` mỗi step; (3) thử amp fp16 — train chậm hơn 11%, bỏ; (4) infer-bs256 — tăng batch inference lên 256 → 20,068 img/s (11× baseline); (5) cuda-graph — capture cả step train thành một CUDA graph → train 1,266 img/s (1.54×); (6) graph-amp — thêm fp16 và channels_last bên trong graph → train 2,323 img/s (2.83×), infer 22,369 img/s (12.35×). Export tag graph-amp.

**S2:** Dự đoán trước (commit `1cba156`), rồi đo matrix 3 workload × 4 executor. Sửa `demo_spawn.py` cho đúng `__main__` guard. Viết `executors.py` (process dùng `ProcessPoolExecutor`, async dùng `Semaphore` + `gather`). Shard dùng `crc32` thay `hash()` cho ổn định. Policy queue-based scale giữ p95 wait 2 s so với 152 s của CPU policy. Fit Amdahl cho w1 processes: s ≈ 0.34.

**S3:** Thiết kế hệ thống phân loại kiện hàng LogiX-VN, scale từ 6 lên 600 dây chuyền (2,400 img/s peak). Ba tầng: ingest-preprocess (CPU, 15 pod peak), classifier-gpu (T4, 2 pod peak), diverter-writer (IO/async, 5 pod peak). Scale bằng KEDA theo queue depth + cron pre-warm.

**Checkpoint:** 14/14 hoàn thành. Grader tự chấm 67/67 điểm script. 33 điểm TA chấm tay chưa có.

## 3. Kết quả và bằng chứng

### S1 — GPU

Xem [STACK.md](../../submission/s1/STACK.md), [OPTIMISE.md](../../submission/s1/OPTIMISE.md), [s1.json](../../results/s1.json).

| Tag | Commit | Train img/s | Infer img/s | Thay đổi |
|---|---|---:|---:|---|
| baseline | `a9f4b15` | 821 | 1,811 | — |
| uint8-pre | `2f182b6` | 1,089 (+33%) | 4,069 | Pre-resize, normalize trên GPU |
| no-item | `2bf922d` | 1,158 (+41%) | 2,201 | Bỏ `.item()`, giữ loss trên GPU |
| amp | `654a93d` | 1,033 (−11%) | 4,027 | fp16 autocast, chưa có graph — **chậm hơn** |
| infer-bs256 | `35d98d4` | 1,021 | 20,068 (11×) | Tăng batch inference lên 256 |
| cuda-graph | `5d27574` | 1,266 (1.54×) | 21,840 | Capture step train fp32 thành CUDA graph |
| **graph-amp** (export) | `308a430` | **2,323 (2.83×)** | **22,369 (12.35×)** | fp16 + channels_last trong graph, loss scale tĩnh |

Profile data wait / compute (ms): baseline 8.6 / 23.2 → uint8-pre 0.31 / 17.1. Nghĩa là data pipeline là bottleneck chính ở baseline.

**Tại sao amp không giúp lúc đầu, rồi giúp sau khi có graph:** ở batch 16 step train mất ~13 ms trong khi phép tính chỉ vài ms, nên GPU chủ yếu chờ CPU gọi kernel (launch-bound) và amp còn thêm kernel ép kiểu. CUDA graph một mình chỉ nâng train lên 1.54×; thêm fp16 + channels_last trong graph mới lên 2.83×. Đây là suy luận từ các lần đo, tôi chưa tách riêng từng yếu tố.

**Train speed-up:** 2,323 / 821 = 2.83× (ngưỡng 1.8×), loss tail 1.863 (ngưỡng 2.198). Rủi ro: loss scale tĩnh 128 không có kiểm tra tràn số.

### S2 — Cụm worker

Xem [predictions.yaml](../../submission/s2/predictions.yaml) (commit `1cba156`, trước matrix), [FINDINGS.md](../../submission/s2/FINDINGS.md), [s2.json](../../results/s2.json).

**Matrix (n=8, speed-up so với sequential):**

| Workload | Sequential | Threads | Processes | Async |
|---|---|---:|---:|---:|
| W1 (pure Python) | 2.95 s | 0.93× | 1.90× | 1.01× |
| W2 (hashlib, GIL-free) | 5.33 s | 4.55× | 2.99× | 0.98× |
| W3 (IO-bound) | 7.20 s | 7.83× | 5.05× | 7.88× |

**Dự đoán vs thực tế:**
- W1 threads: dự đoán 1.0×, đo 0.93× — đúng, GIL chặn hoàn toàn
- W2 processes: dự đoán 5.0×, đo 2.99× — sai, pickle overhead lớn hơn dự kiến
- W3 async: dự đoán 7.0×, đo 7.88× — đúng hướng, async nhẹ hơn thread

**Shard:** crc32, 4 worker, 6,000 parcels, 0 trùng lặp, 0 thiếu, imbalance 1.02× ([shard.json](../../results/s2/shard.json)).

**Autoscale:** queue policy p95 wait 2 s, violation 2.0%, cost 287.6 vs CPU policy p95 152 s, violation 94.6%, cost 27,068.4. Queue policy scale 12 lần, peak 10 worker; CPU policy giữ nguyên 1 worker ([autoscale_queue_sim.json](../../results/s2/autoscale_queue_sim.json), [autoscale_cpu_sim.json](../../results/s2/autoscale_cpu_sim.json)).

**Amdahl (w1 processes):** s ≈ 0.34, saturation S(4) = S(8) = 2.21×. Phần serial 34% nên dù tăng worker cũng không vượt ~3× ([scale_w1_processes.json](../../results/s2/scale_w1_processes.json)).

### S3 — Thiết kế scale

Xem [design.yaml](../../submission/s3/design.yaml), [DESIGN.md](../../submission/s3/DESIGN.md), và manifests:
- [classifier.yaml](../../submission/s3/manifests/classifier.yaml) — GPU pod với readiness gate, PDB, topology spread
- [ingest.yaml](../../submission/s3/manifests/ingest.yaml) — CPU preprocess (4 process/pod) và IO writer
- [autoscaling.yaml](../../submission/s3/manifests/autoscaling.yaml) — KEDA ScaledObject, redis-streams trigger, cron pre-warm

Ứng dụng: LogiX-VN parcel sorter vision — camera trên 600 băng chuyền, ResNet-18 phân loại kiện hàng, SLO p95 200 ms, peak 2,400 rps.

Tám câu hỏi được trả lời trong [DESIGN.md](../../submission/s3/DESIGN.md):
1. Kiến trúc 3 tầng và sizing (mục 1)
2. Tại sao scale theo queue depth, không theo CPU (mục 2)
3. Cold start và cron pre-warm (mục 3)
4. GPU sharing: dedicated vs MPS vs MIG (mục 4)
5. Failure modes (mục 5)
6. Cost: $41.84/ngày, $0.000605/1k ảnh (mục 6)
7. Breakeven CPU vs GPU inference (mục 7)
8. Spot và MPS options (mục 8)

## 4. Quyết định kỹ thuật

**1. Chọn `crc32` thay `hash()` cho shard:**
- `hash()` trong Python bật PYTHONHASHSEED mặc định, mỗi process ra giá trị khác nhau → các worker không đồng thuận về phân vùng. `crc32` cho kết quả ổn định xuyên suốt mọi process.
- Bằng chứng: shard.json — 0 duplicate, 0 missing, imbalance 1.02×. Commit `70838b5`.

**2. Queue-based policy thay vì CPU-based:**
- CPU policy theo ngưỡng utilization, nhưng khi burst đến thì metric CPU cập nhật chậm (vài giây) và chỉ phản ánh worker hiện tại, không phản ánh hàng đợi đang dồn.
- Queue policy nhìn trực tiếp vào `waiting`, phản ứng ngay khi burst bắt đầu.
- Con số bảo vệ: p95 wait 2 s (queue) vs 152 s (CPU), cost 287.6 vs 27,068.4. Nguồn: `autoscale_queue_sim.json` và `autoscale_cpu_sim.json`, seed 1866, cold_s 0.19 s.
- Nếu cold_s tăng lên 40 s (grader hidden seed), policy vẫn giữ `hold = max(DECIDE_EVERY, cold_s)` nên không scale down quá sớm.

**3. Chọn batch 256 cho inference, giữ batch 16 cho train:**
- Inference không cần backward pass, GPU memory đủ cho batch lớn → throughput tăng 11× (20,068 vs 1,811 img/s; tag graph-amp cuối cùng đạt 22,369).
- Train giữ batch 16 và lr 0.05: tăng batch làm số step giảm nên loss tail có thể vượt ngưỡng 1.15× baseline; tăng tốc train bằng CUDA graph + fp16 thì không đổi dynamics (loss tail 1.863 so với 1.911).

**4. 4 process/pod cho ingest (không phải 8):**
- S2 scale curve: S(4) = 2.21×, S(8) = 2.21× — thêm worker không nhanh hơn do phần serial 34% (Amdahl s = 0.34).
- Dùng 4 tiết kiệm CPU và memory mà không mất throughput. Commit `25897a5`, file `scale_w1_processes.json`.

## 5. Khó khăn và cách xử lý

**1. `demo_spawn.py` lỗi trên Windows:**
- Dấu hiệu: chạy trực tiếp bị `RuntimeError: freeze_support()` vì spawn method re-import module, mỗi child tạo pool mới.
- Xử lý: đưa `set_start_method` và `ProcessPoolExecutor` vào trong `if __name__ == "__main__":` guard. Commit `70838b5`.

**2. Lambda không pickle được với spawn:**
- Dấu hiệu: `PicklingError` khi truyền lambda vào `ProcessPoolExecutor`.
- Xử lý: thay lambda bằng module-level function, truyền args qua `zip(*tasks)`. Commit `70838b5`.

**3. `hash()` cho shard bị salted:**
- Dấu hiệu: chạy shard 2 lần cho kết quả khác nhau (PYTHONHASHSEED random mỗi lần).
- Xử lý: dùng `zlib.crc32` — deterministic, không phụ thuộc seed. Commit `70838b5`.

**4. AMP chậm hơn ở batch 16, và lỗi capture CUDA graph:**
- Dấu hiệu: train 1,033 img/s với amp vs 1,158 img/s không amp (−11%). Sau đó capture graph báo `AccumulateGrad has a stale reference to the default stream`.
- Xử lý: ghi nhận amp là không hiệu quả khi chưa có graph (commit `654a93d`); `del loss` sau mỗi step chạy thường (`5d27574`); rồi bật lại fp16 + channels_last trong graph, thay `GradScaler` bằng loss scale tĩnh vì `GradScaler` đồng bộ với CPU nên không capture được (`308a430`). Chạy lại: 2,323 img/s, loss tail 1.863.

**5. UnicodeEncodeError trên Windows console (cp1252):**
- Dấu hiệu: in tiếng Việt trong `python -c` gây crash.
- Xử lý: dùng `PYTHONUTF8=1` cho mọi lệnh Python. Dùng ASCII cho analysis script.

## 6. Tự đánh giá

### Điểm script (tự chấm qua `python run.py grade`): 67/67

| Mục | Điểm | Ghi chú |
|---|---|---|
| s1.baseline valid on a GPU | 3/3 | Colab Tesla T4 |
| s1.≥3 optimised runs | 6/6 | agreement ≥ 0.98 |
| s1.infer speed-up | 8/8 | 12.35× (ngưỡng 3.0×) |
| s1.train speed-up | 4/4 | 2.83× (ngưỡng 1.8×), loss tail 1.863 |
| s1.timings consistent + s1.json | 2/2 + 2/2 | |
| s2.predictions saved before measuring | 3/3 | commit `1cba156` |
| s2.matrix 12/12 | 6/6 | |
| s2.demo_spawn | 3/3 | |
| s2.shard exactly once + imbalance | 4/4 + 3/3 | 1.02× |
| s2.queue policy cost | 8/8 | ×0.83, ×0.84, ×0.43, ×0.86, ×0.75, ×0.84 |
| s2.w1 scaling curve | 3/3 | |
| s3.consistency checks | 12/12 | 22/22 checks |

Các ngưỡng GPU này là provisional, grader tự ghi chưa calibrate.

### Điểm TA chấm tay: chưa có (33 điểm)

Phần TA chấm bao gồm: chất lượng giải thích trong STACK.md, OPTIMISE.md, FINDINGS.md, DESIGN.md, và vấn đáp.

### Mục chưa đạt / giới hạn bằng chứng

- Điểm script không còn mục thiếu, nhưng 33 điểm TA chưa có.
- `results/s2/*_sim.json` được chạy khi `T_cold` trong s1.json còn là 0.19 s; sau khi export lại tag graph-amp giá trị này là 0.32 s. Tôi chưa chạy lại các mô phỏng S2.
- Số liệu cuda-graph (1,266 img/s) lấy từ log Colab, không có file `bench_cuda-graph.json` trong repo.

### Công cụ AI đã sử dụng
- **Claude** 
- **Mục đích:** tạo bản nháp để tham khảo cấu trúc và nội dung, sau đó kiểm tra và chỉnh sửa cho phù hợp.
- **Tự kiểm chứng:** tất cả số liệu trong báo cáo đều lấy từ file kết quả đo thực tế (`results/`), không bịa. Các giả định chưa đo (giá GPU, decode time, cold start) được ghi rõ trong DESIGN.md.

## 7. Tài liệu tham khảo

- PyTorch documentation: AMP, DataLoader, CUDA semantics — https://pytorch.org/docs/stable/
- Python multiprocessing: spawn start method, pickle limitations — https://docs.python.org/3/library/multiprocessing.html
- KEDA documentation: redis-streams scaler, cron trigger — https://keda.sh/docs/
- Kubernetes documentation: PodDisruptionBudget, topology spread — https://kubernetes.io/docs/
- Amdahl's law: Wikipedia — https://en.wikipedia.org/wiki/Amdahl%27s_law
- Lab repo RULES.md và các file hướng dẫn trong `lab/`
