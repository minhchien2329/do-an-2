# Đồ án 2 — Nhận dạng chữ số viết tay trên MNIST

TinyDigitCNN có 5.018 tham số. Mô hình được huấn luyện bằng PyTorch, triển khai suy luận bằng C và lượng tử hóa INT8 để chuẩn bị cho bước thiết kế RTL.

| Bước | Nội dung | Thư mục |
|---|---|---|
| 1 | Huấn luyện mô hình, checkpoint và đánh giá | [01-model-ai](01-model-ai/) |
| 2 | Suy luận C với tham số FP32 | [02-c-fp32](02-c-fp32/) |
| 3 | So sánh PTQ và QAT, xuất tham số INT8 | [03-ptq-qat-int8](03-ptq-qat-int8/) |
| 4 | Suy luận C với INT8 và đối chiếu Python | [04-c-int8](04-c-int8/) |
| 5 | Mô phỏng RTL, đối chiếu bản C, tổng hợp và kiểm tra timing KV260 | [05-rtl-vivado](05-rtl-vivado/) |

Báo cáo Word nằm trong [bao-cao](bao-cao/). Các bước dùng chung dữ liệu MNIST trong `data/MNIST/raw`.

## Chạy từ thư mục gốc

```powershell
# Bước 1. Dùng Python có PyTorch, torchvision, NumPy, matplotlib và Pillow.
python 01-model-ai/train_modern_digit_resnet.py

# Bước 2. Xuất lại tham số, build và demo FP32.
python 02-c-fp32/export_weights.py
gcc -O2 -o 02-c-fp32/digit_cnn.exe 02-c-fp32/digit_cnn.c -lm
.\02-c-fp32\digit_cnn.exe 0

# Bước 3. Tạo lại tham số và kết quả PTQ/QAT.
python 03-ptq-qat-int8/quantize_int8.py

# Bước 4. Build và demo INT8.
gcc -O2 -o 04-c-int8/digit_cnn_int8.exe 04-c-int8/digit_cnn_int8.c -lm
.\04-c-int8\digit_cnn_int8.exe 03-ptq-qat-int8/weights_ptq_int8.bin 0
.\04-c-int8\digit_cnn_int8.exe 03-ptq-qat-int8/weights_qat_int8.bin 0 03-ptq-qat-int8/int8_predictions.txt
```

Checkpoint, trọng số và executable đã có sẵn. Có thể chạy các lệnh demo trực tiếp trên Windows. Lần đo đã lưu cho kết quả FP32 98,62%, PTQ 98,63% và QAT 98,91% trên 10.000 ảnh test. Bản C QAT khớp cả 10.000 nhãn dự đoán của bản tham chiếu Python.

## Bước 5 — Mô phỏng RTL trên Vivado

[Bản BRAM và tích hợp PS–PL cho KV260](05-rtl-vivado/kv260-soc/) có
testbench nạp trực tiếp, waveform, kết quả timing 100 MHz và mã ứng dụng PS.
Tải [báo cáo tiến độ bước 5 đã cập nhật](bao-cao/B%C3%A1o%20c%C3%A1o%20ti%E1%BA%BFn%20%C4%91%E1%BB%99%20%C4%91%E1%BB%93%20%C3%A1n%202%20-%20B%C6%B0%E1%BB%9Bc%205%20%28Vivado%29.docx)
để xem hình waveform BRAM, số liệu post-route và phạm vi đã kiểm chứng.
Các số liệu bên dưới mô tả bản RTL đầu tiên dùng LUTRAM.

Mở PowerShell ở thư mục gốc repository và chạy:

```powershell
.\05-rtl-vivado\run_network_sim.ps1 -VivadoBin 'D:\vivado\2026.1\Vivado\bin'
```

Thay đường dẫn bằng thư mục `bin` của Vivado 2026.1 trên máy. Bộ dữ liệu
đối chiếu có sẵn trong repository. Script in kết quả từng ảnh và đường dẫn
`network.wdb` để xem waveform.

Kết quả Vivado Simulator trên **10 ảnh test MNIST đầu tiên**: **100/100 logit
INT32 và 10/10 dự đoán khớp bản C QAT INT8**. Ảnh số 0 có nhãn thật là 7,
cả hai bản đều dự đoán 7.

Vivado cũng đã tổng hợp và định tuyến riêng khối RTL cho chip KV260
`xck26-sfvc784-2LV-c`. Ở mục tiêu 100 MHz, setup sau định tuyến chưa đạt
(WNS −2,975 ns), còn hold đạt trên các đường đã ràng buộc (WHS +0,101 ns).
Phần PS–PL và thử nghiệm trên board là các bước tiếp theo.

Xem [hướng dẫn và kết quả chi tiết](05-rtl-vivado/README.md),
[báo cáo timing và tài nguyên](05-rtl-vivado/kv260-reports/) hoặc
[checkpoint và waveform đã lưu](05-rtl-vivado/kv260-artifacts/).
