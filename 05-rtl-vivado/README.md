# Bước 5 — Mô phỏng RTL TinyDigitCNN INT8 trên Vivado

Bản tiếp theo dùng BRAM đồng bộ và giao tiếp PS–PL được lưu tại
[kv260-soc](kv260-soc/). Số liệu bên dưới thuộc bản RTL đầu tiên dùng LUTRAM.

Trạng thái: RTL TinyDigitCNN QAT INT8 đã chạy mô phỏng hành vi trên Vivado 2026.1.
Với 10 ảnh test MNIST đầu tiên, 100/100 logit INT32 và 10/10 dự đoán khớp bản C.
Đã tổng hợp và định tuyến khối RTL độc lập trên part KV260. Setup chưa đạt 100 MHz.
Tích hợp PS–PL, ánh xạ BRAM và chạy trên board là các phần tiếp theo.

## Tổng hợp và timing trên KV260

Chạy từ thư mục gốc repository với Vivado 2026.1:

```powershell
.\05-rtl-vivado\run_kv260_timing.ps1 -PeriodNs 10
```

Script chọn part `xck26-sfvc784-2LV-c` và áp ràng buộc clock 10 ns
(100 MHz). Luồng out-of-context chạy tổng hợp, tối ưu, placement,
tối ưu vật lý và định tuyến cho riêng `tiny_digit_int8`. Report và
checkpoint lưu tại thư mục tạm mà script in ra.

| Giai đoạn | WNS setup (ns) | TNS setup (ns) | Endpoint lỗi setup | WHS hold (ns) |
|---|---:|---:|---:|---:|
| Sau tổng hợp | −2,594 | −1.649,219 | 658 | +0,136 |
| Sau định tuyến | −2,975 | −1.878,067 | 694 | +0,101 |

Sau định tuyến, 2.202/2.202 net cần định tuyến đã hoàn tất, không có
lỗi routing. Tài nguyên gồm 2.760 CLB LUT (1.646 LUT làm bộ nhớ),
149 thanh ghi, 3 DSP và 0 Block RAM Tile.

Đường setup xấu nhất đi từ thanh ghi `position_reg[1]_replica` đến
bộ đệm `bank_a`, với data path delay 12,819 ns. Bản hiện tại chưa
đạt setup ở 100 MHz, dù các đường hold được kiểm tra đều đạt.
Bước tối ưu tiếp theo là chia đường đọc bộ nhớ, MAC và đổi thang thành
các giai đoạn có thanh ghi, kết hợp bộ nhớ đọc đồng bộ để suy diễn BRAM.

Phạm vi số đo là các đường nội bộ có ràng buộc clock trong khối độc lập.
Clock buffer của hệ thống và các đường biên PS–PL chưa được ràng buộc;
cần đo lại trên thiết kế tích hợp trước khi kết luận timing toàn hệ thống.
Xem [báo cáo Vivado](kv260-reports/) của lần chạy 100 MHz.

### File đã lưu để trình bày

| File | Nội dung |
|---|---|
| [synth.dcp](kv260-artifacts/synth.dcp) | Checkpoint sau tổng hợp |
| [route.dcp](kv260-artifacts/route.dcp) | Checkpoint sau định tuyến |
| [network.wdb](kv260-artifacts/network.wdb) | Waveform mô phỏng hành vi toàn mạng và đối chiếu với C |
| [route_timing.rpt](kv260-reports/route_timing.rpt) | Timing setup/hold sau định tuyến |
| [route_utilization.rpt](kv260-reports/route_utilization.rpt) | Tài nguyên sau định tuyến |

Trong Tcl Console của Vivado 2026.1, dùng `open_checkpoint` với đường dẫn
đến file DCP đã tải. File WDB lưu tín hiệu mô phỏng và có thể mở bằng
`open_wave_database` với đường dẫn đến file. Các báo cáo RPT là văn bản
và có thể đọc trực tiếp trên GitHub.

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

Mô phỏng hiện tại nạp dữ liệu qua cổng ghi của module RTL và chạy độc lập với PS. Bước tích hợp sẽ ánh xạ các buffer sang BRAM và thay trình nạp của testbench bằng giao tiếp từ PS. Sau khi tích hợp cần đo lại tài nguyên và timing của toàn hệ thống trước khi chạy trên KV260.
