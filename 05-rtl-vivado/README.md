# Bước 5 — Mô phỏng RTL TinyDigitCNN INT8 trên Vivado

Trạng thái: RTL TinyDigitCNN QAT INT8 đã chạy mô phỏng hành vi trên Vivado 2026.1.
Với 10 ảnh test MNIST đầu tiên, 100/100 logit INT32 và 10/10 dự đoán khớp bản C.
Tích hợp PS–PL, ánh xạ BRAM, tổng hợp, timing và chạy trên KV260 là các phần tiếp theo.

## Chạy lại mô phỏng toàn mạng

Từ thư mục gốc repository trong PowerShell:

```powershell
.\05-rtl-vivado\run_network_sim.ps1
```

Nếu Vivado nằm ở vị trí khác, truyền `-VivadoBin 'đường-dẫn-tới-thư-mục-bin'`.
Script gọi xvlog, xelab và xsim, kiểm tra dòng PASS và in đường dẫn waveform
`network.wdb`. Các file phát sinh nằm trong thư mục tạm của lần chạy.

RTL trong `tiny_digit_int8.sv` dùng một MAC INT8 cộng dồn INT32 và hai buffer
activation luân phiên. Testbench `tb_tiny_digit_int8.sv` nạp trọng số, bias và
shift một lần, rồi lần lượt nạp 10 ảnh qua cổng ghi của RTL. Mỗi ảnh được
kiểm tra đúng thứ tự 10 logit và kết quả Argmax. `network_vectors.mem` lấy
kết quả chuẩn trực tiếp từ bản C QAT thông qua `export_network.c`.

Tạo lại dữ liệu khi thay trọng số hoặc thay chương trình C:

```powershell
$exporter = Join-Path ([IO.Path]::GetTempPath()) 'da2-export-network.exe'
gcc -O2 -o $exporter 05-rtl-vivado/export_network.c -lm
& $exporter
```

## Kết quả đối chiếu

Bảng dưới đây ghi lại lần chạy trên Vivado Simulator 2026.1 với ảnh test
MNIST số 0 đến 9. Mỗi ảnh được kiểm tra theo đúng chỉ số lớp và giá trị của
cả 10 logit INT32.

| Ảnh test | Nhãn thật | Bản C | RTL | Logit khớp |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7 | 7 | 7 | 10/10 |
| 1 | 2 | 2 | 2 | 10/10 |
| 2 | 1 | 1 | 1 | 10/10 |
| 3 | 0 | 0 | 0 | 10/10 |
| 4 | 4 | 4 | 4 | 10/10 |
| 5 | 1 | 1 | 1 | 10/10 |
| 6 | 4 | 4 | 4 | 10/10 |
| 7 | 9 | 9 | 9 | 10/10 |
| 8 | 5 | 5 | 5 | 10/10 |
| 9 | 9 | 9 | 9 | 10/10 |

```text
PASS: 10/10 predictions and 100/100 INT32 logits match C
```

Waveform ghi các tín hiệu `start`, `busy`, `done`, `logit_valid`,
`logit_index`, `logit`, `prediction` và `dut/stage`.

## Kế hoạch tích hợp phần cứng

Thiết kế dự kiến dùng QAT INT8 từ bước 3 và đối chiếu với bản C ở bước 4. Trên SoC, PS sẽ truyền tham số xuống PL để lưu trong BRAM. PL chạy suy luận rồi trả kết quả về PS để hiển thị.

Mô phỏng hiện tại nạp dữ liệu qua cổng ghi của module RTL và chạy độc lập với PS. Bước tích hợp sẽ ánh xạ các buffer sang BRAM và thay trình nạp của testbench bằng giao tiếp từ PS. Cần đo tài nguyên và timing sau tổng hợp trước khi chạy trên KV260.
