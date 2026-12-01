# LogiX-VN parcel sorter vision · từ 6 dây chuyền lên 600

Số máy đọc ở [design.yaml](design.yaml), manifest ở [manifests/](manifests/). Bằng chứng: [results/s1.json](../../results/s1.json) (Tesla T4) và [results/s2.json](../../results/s2.json) (laptop 12 vCPU).

**Tóm tắt 30 giây:** ở 100× tải, GPU **không** phải nút thắt. Model ở S1 chạy được 4,027 ảnh/s ngay ở batch 16, nên 2 con T4 là đủ cho peak 2,400 ảnh/s. Tầng đắt và dễ vỡ nhất là tiền xử lý bằng Python trên CPU (15 pod lúc peak), và mọi tầng phải scale theo **hàng đợi** chứ không theo CPU.

## 1. Ứng dụng và tải

Camera chụp mỗi kiện trên băng chuyền. Ảnh được resize về 64×64 và phân loại bằng ResNet-18 (đúng model ở S1). Kết quả gửi về PLC để bộ gạt đẩy kiện vào đúng làn.

Đường đi của một request: `camera → stream "frames" → ingest (decode + resize, CPU) → stream "preprocessed" → classifier (GPU) → stream "decisions" → diverter-writer (PLC/DB, IO)`.

| Giả định | Giá trị | Vì sao |
|---|---|---|
| Quy mô | 600 dây chuyền | Hiện 1 máy phục vụ khoảng 6 dây chuyền, nhân 100 |
| λ peak | 2,400 ảnh/s | 600 dây × 4 kiện/s ở ca tối |
| peak / avg | 3 | Ca 18:00–24:00 chạy 2,400/s; 18 giờ còn lại khoảng 267/s; trung bình 800/s, tức 69.12 M ảnh/ngày |
| SLO p95 | 200 ms | Băng chạy 2 m/s, camera cách cổng gạt 0.5 m nên có 250 ms; trừ 50 ms cho PLC kích hoạt |

**Nếu giả định sai:** nếu dây chạy 6 kiện/s thay vì 4, λ = 3,600/s. Khi đó ingest cần ⌈3600/165.6⌉ = 22 pod, còn GPU vẫn đủ ở 2 replica (3,600 < 2 × 4,000 × 0.5 = 4,000). Tầng GPU chỉ phải tăng lên 3 replica khi λ > 4,000/s, tức khoảng 6.7 kiện/s mỗi dây.

## 2. Nút thắt nằm ở đâu

| Bước | Loại | Bằng chứng |
|---|---|---|
| Decode JPEG + resize | **CPU-bound, Python giữ GIL** | S1 baseline: chờ dữ liệu 8.6 ms/step, chiếm 27% step (profile baseline). S2: W1 threads chỉ 0.93×, tức thêm thread vô ích; processes bão hòa ở S(4) = S(8) = 2.21 |
| Phân loại ResNet-18 | GPU-bound | S1: 4,027 ảnh/s ở batch 16 (amp), 20,068 ảnh/s ở batch 256 (`X_gpu_img_s` trong s1.json) |
| Ghi PLC/DB | IO-bound | S2: W3 async 7.88×, threads 7.83×, processes chỉ 5.05× |

Hệ quả rút ra:
- **Tiền xử lý:** mỗi pod chạy đúng 4 process. Đường scaling ở S2 cho thấy 8 process không nhanh hơn 4 (S = 2.21 ở cả hai), nên thêm process chỉ tốn RAM. Muốn tăng throughput thì tăng số pod, không tăng process.
- **Ghi PLC/DB:** dùng asyncio có semaphore (giống `run_async` ở S2) thay vì process.
- **Ảnh gửi sang GPU:** giữ dạng uint8 như tag `uint8-pre` ở S1. Dữ liệu copy nhỏ hơn float32 4 lần, chờ dữ liệu giảm từ 8.6 xuống 0.3 ms.

## 3. Sizing

`replicas = ⌈λ·share / (X·ρ)⌉`, `L = λW`, headroom = `λ·T_cold`.

| Tầng | X (ảnh/s/replica) | ρ | Replica peak | Replica min | W | L = λW | T_cold | λ·T_cold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ingest-preprocess | 276 | 0.6 | ⌈14.49⌉ = **15** | 5 | 20 ms | 48 | 8 s | 19,200 ảnh |
| classifier-gpu | 4,000 | 0.5 | ⌈1.2⌉ = **2** | 1 | 10 ms | 24 | 60 s | 144,000 ảnh |
| diverter-writer | 800 | 0.7 | ⌈4.29⌉ = **5** | 2 | 60 ms | 144 | 3 s | 7,200 ảnh |

Nguồn của X:
- **ingest:** giả định decode JPEG ~8 ms/ảnh, tức 125 ảnh/s mỗi process. Nhân với S(4) = 2.21 đo ở S2 ra 276 ảnh/s mỗi pod 4 process.
- **classifier:** dùng số của S1 tag `amp`, batch 16: 4,027 ảnh/s, p95 3.9 ms.
  - Không dùng batch 256 (20,068 ảnh/s), vì muốn gom đủ 256 ảnh phải đợi 256/2400 = 107 ms lúc peak và 960 ms lúc vắng. Mức đó phá SLO 200 ms.
  - Chọn batch động tối đa 16, chờ tối đa 4 ms.
  - Để ρ = 0.5 vì X đo trong bench không tính overhead mạng và hàng đợi.
- **writer:** 64 request đồng thời, mỗi request ~60 ms (giống W3), ra khoảng 1,067/s. Lấy 800 cho an toàn.

**Ngân sách độ trễ:** 20 + 10 + 60 = 90 ms trên đường đi, còn lại 110 ms cho chờ hàng đợi và mạng, vẫn trong SLO 200 ms.

**Headroom `λ·T_cold`:** GPU pod mới mất khoảng 60 s mới Ready (không phải 0.19 s như `T_cold` ở S1; con số đó chỉ đo lúc model đã nằm sẵn trong process). Trong 60 s đó có 144,000 ảnh tới. Vì vậy:
- Không thể đợi hàng đợi dài rồi mới scale GPU. Cần giữ `replicas_min` = 1 cả ngày.
- Cron pre-warm lên 2 replica lúc 17:40, trước ca tối.
- 1 replica lúc vắng đã thừa sức: 267 < 2,000 ảnh/s.

## 4. Kiến trúc

```mermaid
flowchart LR
  cam["600 camera<br/>2,400 ảnh/s peak"] --> s1[("Redis stream<br/>frames")]
  s1 --> ing["ingest-preprocess<br/>Deployment · CPU<br/>5–15 pod × 4 process"]
  ing --> s2[("stream<br/>preprocessed<br/>uint8 64×64")]
  s2 --> cls["classifier-gpu<br/>Deployment · T4<br/>1–2 pod, batch ≤16, fp16"]
  cls --> s3[("stream<br/>decisions")]
  s3 --> wr["diverter-writer<br/>Deployment · asyncio<br/>2–5 pod"]
  wr --> plc["PLC bộ gạt"]
  keda["KEDA<br/>queue depth + cron pre-warm"] -.scale.-> ing & cls
  hpa["HPA concurrency"] -.scale.-> wr
  wr -. "quá 200 ms" .-> manual["làn mặc định<br/>kiểm tay"]
```

- **Ba Deployment nối bằng stream:**
  - Hàng đợi giữa các tầng hấp thụ đợt tăng tải trong lúc pod mới đang khởi động.
  - Mỗi tầng scale độc lập theo nút thắt riêng của nó.
- **Không dùng InferenceService (KServe):** request đi qua stream chứ không qua HTTP đồng bộ, nên chỉ cần Deployment cộng KEDA.
- **Không scale theo CPU:**
  - Ở S2, policy kiểu HPA theo CPU **không scale lần nào**. CPU của worker IO chỉ 15% trong khi hàng đợi lên tới 1,264 việc, cho p95 wait **152 s**.
  - Policy theo hàng đợi giữ p95 **2 s**, với chi phí 288 so với 27,068.
  - Tầng writer là IO nên gặp đúng vấn đề này.
  - Tầng GPU cũng vậy: CPU của pod GPU gần như rảnh khi GPU đã đầy.
  - Ngay cả tầng ingest (CPU-bound) cũng dùng độ dài hàng đợi, vì đó là tín hiệu báo trước còn CPU chỉ báo sau.
- **Không giảm scale vội:** `cooldownPeriod` 120 s cho ingest và 600 s cho GPU. Lý do giống policy queue ở S2: giảm vội thì phải trả cold start thêm lần nữa.

## 5. GPU

- **Loại:** Tesla T4 (16 GB, sm_75), đúng máy đo ở S1. Model ResNet-18 nặng khoảng 45 MB, chạy fp16 trên tensor core. VRAM dùng chưa tới 1 GB, nên không cần GPU lớn hơn.
- **Số lượng:** 1 lúc vắng, 2 lúc peak, tối đa 4 khi có sự cố hoặc tải vượt dự kiến.
- **Cách chia GPU: dedicated (1 GPU nguyên mỗi pod).**
  - Lý do không dùng time-slicing: các tiến trình xen nhau trên GPU, làm p95 dao động. Ở S1, chỉ nhiễu của Colab đã đủ đẩy p95 từ 4.2 lên 23.8 ms (tag no-item), mà SLO ở đây là 200 ms cho cả chuỗi.
  - Không dùng MIG vì T4 không hỗ trợ.
  - MPS là ứng viên cho phương án rẻ hơn, xem mục 8.
- **Quota:** nếu node pool T4 dùng chung với team khác (ví dụ team OCR hóa đơn), dùng Kueue với ClusterQueue `sorter`, nominal 2 GPU, borrowingLimit 2.
  - Ca tối 18:00–24:00 không bị team khác chiếm.
  - Ban ngày team khác mượn được GPU rảnh.

## 6. Manifest

- [classifier.yaml](manifests/classifier.yaml):
  - Deployment GPU `nvidia.com/gpu: 1`.
  - `readinessProbe /ready` chỉ trả 200 sau khi weights đã load và chạy xong một batch warmup trên GPU.
  - `startupProbe` cho phép tối đa 120 s.
  - `maxUnavailable: 0`, PodDisruptionBudget `minAvailable: 1`, và trải pod đều qua các zone.
- [ingest.yaml](manifests/ingest.yaml): ingest 4 process mỗi pod, và diverter-writer asyncio 64 in-flight.
- [autoscaling.yaml](manifests/autoscaling.yaml): KEDA ScaledObject theo `pendingEntriesCount` = X·ρ của từng tầng, cộng cron pre-warm trước ca tối.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Đèn hỏng hoặc camera bẩn: ảnh lệch phân phối, model vẫn trả nhãn nhưng sai | Tỉ lệ max softmax < 0.6 theo **từng dây**, so với baseline của chính dây đó; báo động khi > 5% trong 5 phút | Dây đó đi làn kiểm tay, mở ticket bảo trì; các dây khác không ảnh hưởng |
| 18:00 tải tăng 3× trong vài phút, ingest chưa kịp scale | `queue_depth` của stream frames, p95 end-to-end > 150 ms, tỉ lệ kiện đi làn mặc định | Cron pre-warm 17:45; KEDA theo hàng đợi; quá 200 ms thì đẩy về làn mặc định thay vì gạt sai |
| Node T4 mới có driver hoặc image không khớp (câu 1–2 trong STACK.md): `no kernel image is available` | readiness không bao giờ đạt, restart tăng, số replica Ready của classifier < 1 | Ghim phiên bản driver cho node pool; image build sm_75 + PTX; `maxUnavailable: 0` và PDB giữ pod cũ chạy; rollout tự dừng |
| PLC hoặc DB ghi chậm | p95 writer > 100 ms, in-flight > 64/pod | Scale theo concurrency, timeout 120 ms, circuit breaker; kiện về làn mặc định |

## 8. Chi phí và một phương án rẻ hơn

Giả định giá: T4 kèm VM là $0.53/h, vCPU là $0.033/h (giá on-demand tham khảo).

| Tầng | Giờ/ngày | Chi phí/ngày |
|---|---|---:|
| classifier-gpu | 1 × 18 h + 2 × 6 h = **30 GPU-h** (tối thiểu 24, peak 48) | $15.90 |
| ingest-preprocess | (5 × 18 + 15 × 6) pod-h × 4 vCPU = 720 vCPU-h | $23.76 |
| diverter-writer | (2 × 18 + 5 × 6) pod-h × 1 vCPU = 66 vCPU-h | $2.18 |
| **Tổng** | | **$41.84** |

$41.84 / 69.12 M ảnh = **$0.000605 cho mỗi 1,000 ảnh**. Tầng CPU tốn hơn tầng GPU.

**Phương án rẻ hơn 1 · chạy classifier trên CPU, bỏ GPU.**
- Chỉ đáng làm khi một pod 4 vCPU suy luận được ≥ **~300 ảnh/s**.
- Ở 300 ảnh/s cần 120 pod-giờ/ngày, tức $15.84, bằng đúng chi phí GPU. Đó là điểm hòa vốn.
- Ở 200 ảnh/s thì tốn $22.97, đắt hơn GPU. Ở 400 ảnh/s thì $12.67, rẻ hơn.
- Mình chưa đo ResNet-18 64×64 int8 trên CPU, nên đây là thí nghiệm cần làm trước khi quyết định.
- Cái giá: p95 suy luận trên CPU cao hơn, và tranh CPU với tầng ingest.

**Phương án rẻ hơn 2 · dùng T4 spot (~$0.20/h).**
- 30 GPU-h còn $6.00/ngày, tiết kiệm $9.90/ngày.
- Cái giá: node bị thu hồi bất kỳ lúc nào, trong khi pod mới mất khoảng 60 s mới Ready (144,000 ảnh tới trong khoảng đó).
- Chỉ chấp nhận được nếu giữ 1 replica on-demand cố định và chỉ replica thứ 2 lúc peak chạy trên spot.

**Phương án rẻ hơn 3 · MPS: classifier dùng chung T4 với model OCR của team khác.**
- Model chỉ dùng < 1 GB VRAM và 1 replica đã thừa sức lúc vắng. Dùng chung thì giờ GPU lúc vắng tính chia đôi.
- Cái giá: một lỗi CUDA ở tiến trình bên kia có thể kéo sập cả hai. Vì vậy chỉ dùng cho replica lúc vắng, không dùng cho ca tối.
