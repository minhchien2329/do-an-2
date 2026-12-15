# KV260 — TinyDigitCNN INT8 với BRAM và giao tiếp PS–PL

Khối `tiny_digit_bram` chạy Conv1 → Conv2 → Conv3 → Dense → Argmax.
Các pha tạo địa chỉ, đọc BRAM đồng bộ, nhân, cộng và ghi kết quả được
ngăn bằng thanh ghi. Các phép tính INT8/INT32 và quy tắc làm tròn giữ
nguyên như bản tham chiếu C.

Toàn bộ **4.968 trọng số INT8**, **50 bias INT32** và **3 giá trị dịch**
được nạp vào BRAM của PL. Báo cáo ánh xạ của Vivado cho thấy hai RAMB36E2
cho trọng số, một RAMB18E2 cho bias/shift và hai RAMB18E2 cho hai bộ đệm
activation. Thiết kế dùng một MAC tuần tự. Mỗi ảnh mất khoảng **18,33 ms**
thời gian mô phỏng ở 100 MHz, chưa tính thời gian nạp ảnh/tham số.

## 1. Mô phỏng PL độc lập và đối chiếu bản C

Từ thư mục gốc repository trong PowerShell:

```powershell
.\05-rtl-vivado\kv260-soc\run.ps1 -Mode bram-sim
.\05-rtl-vivado\kv260-soc\run.ps1 -Mode axi-sim
```

Có thể truyền `-VivadoBin` nếu Vivado nằm ở vị trí khác và
`-BuildRoot` để chọn một thư mục có đường dẫn ngắn, không dấu.
Testbench BRAM nạp trực tiếp qua cổng ghi của lõi, không cần mô hình PS.
Các ảnh, tham số và logit chuẩn lấy từ `../network_vectors.mem` được
tạo bằng bản C QAT. Testbench AXI dùng các giao dịch AXI4-Lite để kiểm tra
thêm đường nạp và đọc kết quả mà PS sẽ sử dụng.

| Kiểm tra | Kết quả đã chạy trên Vivado Simulator 2026.1 |
|---|---|
| Nạp BRAM trực tiếp, mô phỏng 10 ảnh MNIST | 10/10 dự đoán và 100/100 logit khớp C |
| Nạp qua AXI, start/busy/done và đọc kết quả trên 2 ảnh | 2/2 dự đoán và 20/20 logit khớp C |

Mở `bram_network.wdb` từ thư mục build bằng `open_wave_database`.
Thêm các tín hiệu `load_we`, `load_addr`, `load_data`, `start`, `busy`,
`done`, `logit_valid`, `logit`, `prediction` và `dut/stage` vào waveform.
Nếu mở từ máy này, dùng bản trong thư mục build ASCII do script in ra.
[Waveform và log đã lưu](evidence/).

## 2. Tổng hợp và timing

```powershell
.\05-rtl-vivado\kv260-soc\run.ps1 -Mode ooc
```

Lõi độc lập đã được tổng hợp và định tuyến trên `xck26-sfvc784-2LV-c`
với clock 10 ns. Sau định tuyến, **WNS +3,213 ns**, **WHS +0,091 ns**,
TNS và THS bằng 0. Tài nguyên gồm 710 LUT, 244 thanh ghi, 1 DSP và
3,5 Block RAM Tile (hai RAMB36 và ba RAMB18).
[Timing lõi](evidence/route_timing.rpt) · [Tài nguyên lõi](evidence/route_utilization.rpt)

## 3. PS nạp BRAM, chạy suy luận và đọc kết quả

```powershell
.\05-rtl-vivado\kv260-soc\run.ps1 -Mode soc
```

Vivado tạo block design **Zynq UltraScale+ PS → HPM0 FPD → SmartConnect
→ AXI4-Lite → BRAM/lõi tính toán**. Clock từ `pl_clk0`, reset qua
`proc_sys_reset`. Bộ gia tốc nằm ở **0xA0000000**, vùng địa chỉ 32 KiB.

Bản tích hợp có UART1 đã định tuyến thành công trên part KV260, với
**2.508/2.508 net định tuyến hoàn chỉnh**. Ở chu kỳ 10 ns, kết quả
post-route là **WNS +2,944 ns**, **WHS +0,045 ns**, TNS và THS bằng 0.
Toàn thiết kế dùng 1.336 LUT, 1.061 thanh ghi, 1 DSP và 3,5 Block RAM Tile.
[Timing toàn hệ thống](evidence/soc_timing.rpt) · [Tài nguyên](evidence/soc_utilization.rpt)
· [Checkpoint](evidence/soc_routed.dcp) · [Bitstream](evidence/da2_soc_wrapper.bit)
· [XSA](evidence/da2_kv260.xsa)

| Offset byte | Truy cập | Ý nghĩa |
|---:|---|---|
| `0x0000` | W | Ghi 1 để bắt đầu và xóa cờ done cũ |
| `0x0004` | R | Bit 0 busy, bit 1 done giữ mức cho tới lần start sau |
| `0x0008` | R | Chữ số dự đoán |
| `0x0020 + 4*k` | R | Logit INT32 của lớp k, đọc sau done |
| `0x1000 + 4*n` | W | Nạp word n, ghi đủ 32 bit, khi lõi rảnh |

Ánh xạ word n: **0–783** là ảnh INT8, **784–5751** là trọng số,
**5752–5801** là bias, **5802–5804** là shift. Mỗi giá trị INT8 nằm ở
8 bit thấp của word. Trước khi phát start, PS ghi đầy đủ vùng tham số
và ảnh. Luồng này dùng thanh ghi AXI và không cần DMA.

`ps_main.c` là chương trình Vitis Standalone dành cho Cortex-A53.
Nó ghi tham số và ảnh qua AXI, chờ done có timeout, rồi in nhãn dự đoán,
10 logit và số logit khớp chuẩn qua USB UART1. Header cho ảnh số 0 đã
lưu tại [da2_vectors.h](evidence/da2_vectors.h). Có thể tạo lại bằng:

```powershell
python .\05-rtl-vivado\kv260-soc\export_ps_header.py da2_vectors.h 0
```

Trên máy có **Vitis Embedded Development**, tạo Platform Component từ
`da2_kv260.xsa`, chọn standalone trên `psu_cortexa53_0`. Đặt stdout
của BSP là `psu_uart_1`, tạo Application Component và thêm
`ps_main.c` với `da2_vectors.h`. Sau khi build, chạy trên board qua
JTAG với khởi tạo PS và nạp PL. Terminal USB UART mở ở 115200, 8N1.
Với ảnh số 0, dòng kết quả kỳ vọng là `Label=7 PL=7 C=7 logits=10/10`.
[Hướng dẫn platform standalone của AMD](https://docs.amd.com/r/2026.1-English/ug1209-embedded-design-tutorial/Creating-the-Platform-Project)

Ứng dụng PS chưa được build bằng BSP Cortex-A53 hay chạy trên board
thật trong lần kiểm thử này. Các kết quả mô phỏng dùng testbench nạp
trực tiếp và testbench AXI độc lập.
