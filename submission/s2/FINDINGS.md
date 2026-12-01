# S2 · Phân tích song song trên laptop

Môi trường: Windows 10, AMD64, 12 vCPU, Python 3.13.12. Dùng n=8 worker cho matrix. Raw ở `results/s2/matrix.json`, `scale_w1_processes.json`, `autoscale_*.json`.

## Phần 1 · Dự đoán so với số đo

### Bảng dự đoán vs thực tế (n=8, speed-up × so với sequential)

| Workload | Mode | Dự đoán | Thực đo | Đánh giá |
|---|---|---:|---:|---|
| W1 route_cost | threads | 1.0 | **0.93** | Đúng hướng — GIL giữ, overhead nhỏ |
| W1 route_cost | processes | 6.0 | **1.90** | ❌ Sai nhiều |
| W1 route_cost | async | 1.0 | **1.01** | Đúng |
| W2 checksum | threads | 6.0 | **4.55** | Lạc quan — đúng hướng |
| W2 checksum | processes | 5.0 | **2.99** | Lạc quan — đúng hướng |
| W2 checksum | async | 1.0 | **0.98** | Đúng |
| W3 remote_call | threads | 7.0 | **7.83** | Đúng |
| W3 remote_call | processes | 5.0 | **5.05** | Đúng |
| W3 remote_call | async | 7.0 | **7.88** | Đúng |

### Giải thích các ô đoán sai

**W1 processes đoán 6×, thực 1.90×** — Đây là ô sai lớn nhất. Lý do:
- Mỗi task W1 chỉ chạy ~0.22s (= 3.51s / 16 task).
- Với `spawn`, mỗi process phải khởi động Python mới rồi import lại module trước khi nhận việc. Overhead này đo được tăng dần: n=2 tốn thêm 0.44s, n=4 thêm 0.71s, n=8 thêm 1.15s.
- Khi overhead spawn (~0.14s/process) lớn hơn lợi ích parallelism trên task nhỏ, tăng worker không còn hiệu quả. Nếu task lớn hơn (ví dụ steps = 8M thay vì 800k), processes sẽ gần đúng dự đoán hơn.

**W2 threads đoán 6×, thực 4.55×** — Đúng hướng nhưng lạc quan:
- `hashlib.sha256` nhả GIL trong vòng lặp C, nên threads thực sự song song.
- Nhưng với 16 task trên 8 thread, mỗi thread nhận 2 task nối tiếp. Thêm vào đó, 8 thread cùng đọc 1 MB block từ bộ nhớ, tạo ra tranh chấp memory bandwidth.
- 4.55× vẫn là tốt, chỉ không đạt giới hạn lý thuyết 8×.

**W2 processes đoán 5×, thực 2.99×** — Overhead IPC lớn hơn dự đoán:
- Mỗi task trả về chuỗi hex 16 ký tự, nhưng `multiprocessing` phải pickle/unpickle kết quả qua pipe. Với 16 task × overhead IPC + spawn, tổng thấp hơn threads (không có IPC).

## Phần 2 · Định luật Amdahl

### Dữ liệu đo (W1, processes)

| n process | Thời gian (s) | S(n) | Hiệu suất S(n)/n |
|---|---:|---:|---:|
| 1 | 3.511 | 1.00 | 100% |
| 2 | 2.193 | 1.60 | 80% |
| 4 | 1.589 | 2.21 | 55% |
| 8 | 1.586 | 2.21 | 28% |

### Fit hệ số s

Dùng `S(n) = 1 / (s + (1−s)/n)`, fit least-squares trên ba điểm n=2,4,8: **s ≈ 0.34**.

Tuy nhiên, S(4) ≈ S(8) = 2.21× — đường cong bão hòa sớm hơn Amdahl thuần dự đoán. Lý do: với chỉ 16 task nhỏ (mỗi task ~0.22s), **overhead spawn tăng tuyến tính với n** và trở thành bottleneck chính khi n vượt 4. Nếu xem overhead là phần serial tương đương: s_effective(n=8) = (n − S) / (S × (n−1)) ≈ 0.37.

**Giá trị s = 0.34 nói gì:**
- ~34% thời gian không song song được — gồm: (a) spawn + import mỗi worker, (b) pickle/unpickle qua pipe, (c) phần sequential khởi tạo pool và ghép kết quả.
- Giới hạn lý thuyết Amdahl: S_max = 1/s ≈ 2.9×, nhất quán với số đo (đỉnh 2.21× chưa đến giới hạn vì n=8 không đủ lớn để vượt overhead).
- Nếu task lớn hơn 10× hoặc dùng `forkserver` thay `spawn`, overhead giảm và s_effective sẽ nhỏ hơn nhiều.

## Phần 3 · So sánh policy CPU vs Queue

Môi trường mô phỏng: seed=1866, T_cold=0.19s, capacity=8 task/s/worker, 90s traffic, SLO 2s.

### Kết quả

| Metric | policy_cpu | policy_queue | Thay đổi |
|---|---:|---:|---|
| p95 wait (s) | 152 | **2** | −98.7% |
| SLO violation rate | 94.6% | 2.0% | −92.6 pp |
| worker-seconds | 235 | 280 | +19% |
| late task-seconds | 134,167 | 38 | −99.97% |
| **total cost** | **27,068** | **288** | **−98.9%** |
| scale changes | 0 | 12 | — |
| tasks served | 1,857 | 1,857 | — |

### Phân tích

**Policy CPU (HPA-style) không scale lên:**
- W3 là IO-bound: worker chỉ tốn ~15% CPU mỗi giây, dù đang phục vụ ở công suất tối đa.
- CPU metric không phản ánh hàng đợi đang tích lũy. Policy CPU nhìn thấy CPU = 15%, target = 60% → ratio = 0.25 → muốn giảm worker. Hàng đợi cứ dài ra mà không có tín hiệu để scale.
- Kết quả: 0 lần scale trong 90s, hàng đợi tích đến 1,264 task chờ (chỉ 1 worker suốt 90s) → p95 wait = 152s. Policy queue giữ hàng đợi tối đa 97 task với đỉnh 10 worker.

**Policy Queue scale đúng lúc:**
- Tính số worker cần từ: (tốc độ hàng đến + phần tồn đọng cần giải quyết) / capacity.
- Worker đang khởi động được đếm vào nhu cầu hiện tại, tránh overscale.
- Scale-down bị delay ~T_cold để tránh phải trả lại cold start ngay sau.
- 12 lần scale trong 90s, p95 wait = 2s (đúng SLO), chi phí 288 — rẻ hơn policy CPU 94×.

**Vì sao queue rẻ hơn nhiều dù dùng nhiều worker-seconds hơn:**
- Policy queue: 280 worker-seconds + 0.2 × 38 late-seconds = 280 + 7.6 = **288**.
- Policy CPU: 235 worker-seconds + 0.2 × 134,167 late-seconds = 235 + 26,833 = **27,068**.
- Chi phí chủ yếu đến từ phạt late tasks, không phải từ worker. Giữ ít worker nhưng để task chờ quá SLO thì đắt hơn nhiều so với scale lên kịp thời.
