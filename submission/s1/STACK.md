# S1 · Stack phần cứng → framework

Nguồn: [results/env.json](../../results/env.json) (`python run.py check env` trên Colab).

## Chuỗi stack của máy đo

```
Tesla T4 · Turing · compute capability 7.5 (sm_75) · 15360 MiB VRAM
  └─ NVIDIA driver 580.82.07            (kernel module + libcuda.so, do Colab cài)
      └─ CUDA runtime 13.0              (đóng gói trong wheel torch 2.14.1+cu130)
          └─ cuDNN 9.28 (92800)         (kernel conv/BN, cũng đi kèm wheel)
              └─ PyTorch 2.14.1 · Python 3.13.16
                  └─ lab/s1/pipeline.py (ResNet-18)
Host: Linux 6.6.159+, x86_64, 2 vCPU
```

**Tầng do nền tảng (Colab) quản lý:** GPU hardware (Tesla T4), NVIDIA driver (580.82.07), OS kernel (Linux 6.6.159+), CPU (2 vCPU). Người dùng không cài được driver trên Colab — Google quản lý toàn bộ phần cứng và driver.

**Tầng đi theo `pip install`:** PyTorch wheel (`torch 2.14.1+cu130`) mang theo CUDA runtime 13.0 và cuDNN 9.28 bên trong. Khi `pip install torch`, cả CUDA toolkit lẫn cuDNN đều được cài cùng wheel — không cần cài CUDA system-wide riêng.

**Driver phải hỗ trợ tối thiểu CUDA bao nhiêu?** CUDA 13.0 yêu cầu driver tối thiểu phiên bản ≥ 570 (theo bảng CUDA–driver compatibility của NVIDIA). Driver 580.82.07 trên Colab đáp ứng thừa.

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

**Lỗi cụ thể:** Khi `import torch` hoặc gọi `torch.cuda.is_available()`, nếu wheel cần CUDA runtime version cao hơn driver cho phép, sẽ báo lỗi kiểu:
```
RuntimeError: The NVIDIA driver on your system is too old (found version XXXXX).
Please update your GPU driver by downloading and installing a new version from ...
```
Hoặc `torch.cuda.is_available()` trả về `False` mặc dù có GPU.

**Lỗi nằm ở tầng nào:** giữa tầng **NVIDIA driver** và **CUDA runtime**. Driver expose các API (libcuda.so) mà CUDA runtime gọi. Nếu driver quá cũ, nó không hiểu các API version mới mà runtime yêu cầu → handshake thất bại ngay từ đầu.

**Sửa bằng cách nào:**
- Nâng driver: trên máy tự quản lý (server/workstation) → cài driver mới hơn.
- Chọn wheel `cuXXX` thấp hơn: `pip install torch --index-url https://download.pytorch.org/whl/cu121` (ví dụ cu121 thay cu130).
- Trên Colab: không tự nâng driver được (Google quản lý). Cách duy nhất là chọn wheel PyTorch build cho CUDA version mà driver Colab hỗ trợ. Thực tế Colab thường cài sẵn PyTorch phù hợp, nên ít gặp vấn đề này.

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4 (sm_75)

**`sm_90` là kiến trúc gì:** Hopper (H100). T4 là Turing = `sm_75`. Hai kiến trúc khác nhau hoàn toàn.

**Binary SASS build cho sm_90 có chạy được trên sm_75 không?** Không. SASS (compiled binary) chỉ chạy đúng trên kiến trúc nó được compile. sm_90 binary không chạy trên sm_75 — GPU không hiểu instruction set khác kiến trúc.

**Nếu image có kèm PTX:** PTX là intermediate representation, có thể JIT-compile **lên** kiến trúc mới hơn (sm_75 PTX → chạy trên sm_90 được). Nhưng **không đi xuống**: PTX build cho sm_90 dùng các instruction chỉ có trên Hopper, không thể JIT-compile xuống sm_75 vì thiếu hardware feature.

**Nếu không kèm PTX:** Chỉ có SASS sm_90 → không có gì chạy được trên T4. Fail hoàn toàn.

**Thông báo lỗi PyTorch:**
```
CUDA error: no kernel image is available for execution on the device
```
Lỗi xuất hiện khi chạy operation CUDA đầu tiên (ví dụ `tensor.to("cuda")` hoặc `model(x)` trên GPU), không phải lúc import. PyTorch import thành công, `torch.cuda.is_available()` trả `True` (vì driver vẫn thấy GPU), nhưng khi dispatch kernel thì không tìm được binary phù hợp cho sm_75.
