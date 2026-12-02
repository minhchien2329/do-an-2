# Đồ án 2 — Nhận dạng chữ số viết tay trên MNIST

TinyDigitCNN có 5.018 tham số. Mô hình được huấn luyện bằng PyTorch, triển khai suy luận bằng C và lượng tử hóa INT8 để chuẩn bị cho bước thiết kế RTL.

| Bước | Nội dung | Thư mục |
|---|---|---|
| 1 | Huấn luyện mô hình, checkpoint và đánh giá | [01-model-ai](01-model-ai/) |
| 2 | Suy luận C với tham số FP32 | [02-c-fp32](02-c-fp32/) |
| 3 | So sánh PTQ và QAT, xuất tham số INT8 | [03-ptq-qat-int8](03-ptq-qat-int8/) |
| 4 | Suy luận C với INT8 và đối chiếu Python | [04-c-int8](04-c-int8/) |
| 5 | Kế hoạch RTL trên Vivado | [05-rtl-vivado](05-rtl-vivado/) |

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
