# Bước 5 — Kế hoạch thiết kế RTL trên Vivado

Trạng thái: đang chuẩn bị, chưa có mã RTL hoặc kết quả mô phỏng.

Thiết kế dự kiến dùng QAT INT8 từ bước 3 và đối chiếu với bản C ở bước 4. Trên SoC, PS sẽ truyền tham số xuống PL để lưu trong BRAM. PL chạy suy luận rồi trả kết quả về PS để hiển thị.

Trong mô phỏng, testbench sẽ nạp tham số trực tiếp vào BRAM, cấp ảnh đầu vào và kích hoạt PL. Waveform dùng để kiểm tra tín hiệu khởi động, hoàn tất và kết quả dự đoán. Giai đoạn mô phỏng này có thể chạy độc lập với PS.
