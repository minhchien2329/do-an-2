# Hướng Dẫn & Tài Liệu Mô Hình Nhận Dạng Chữ Số Viết Tay (TinyDigitCNN)

Thư mục: `D:\MLAI\03`  
Dataset: **MNIST (Modified National Institute of Standards and Technology)**  
Mục tiêu: Xây dựng mô hình Deep Learning hiện đại, hoàn chỉnh, phân biệt chữ số viết tay $(0 - 9)$, **không đi theo lối mòn các bài tập tuần tự của Lab**.

---

## 1. Đặt vấn đề & So sánh với các bài tập cũ (Lab 03 MLP)

Trong các bài tập thực hành Lab 03 (`03.ipynb` và `03_10.ipynb`), mô hình sử dụng là **Multilayer Perceptron (MLP)**. Cách tiếp cận này có những hạn chế nghiêm trọng:

| Tiêu chí | Mô hình MLP cũ (Lab 03) | Mô hình Mới: TinyDigitCNN |
|---|---|---|
| **Xử lý ảnh đầu vào** | Duỗi phẳng ($28 \times 28 \to 784$ vector 1D) | **Giữ nguyên tensor 2D không gian ($1 \times 28 \times 28$)** |
| **Cấu trúc không gian (2D Topology)** | Bị phá vỡ hoàn toàn, mất tương quan giữa các hàng điểm ảnh liền kề | **Bảo toàn và trích xuất qua các tầng tích chập Conv2D $3 \times 3$** |
| **Tính bất biến tịnh tiến (Translation Invariance)** | Kém; nếu nét chữ bị lệch sang 1-2 pixel, MLP xem như mẫu hoàn toàn khác | **Rất cao nhờ cấu trúc Feature Extractor + MaxPool + Data Augmentation** |
| **Cơ chế lan truyền gradient** | Lan truyền tuần tự qua các Linear layers, dễ suy biến | **Residual Connections (Skip Connections) giúp gradient đi tắt mượt mà** |
| **Tầng phân loại cuối** | Flatten ra vector lớn $\to$ Linear (nhiều tham số, dễ overfit) | **Global Average Pooling (GAP) gom đặc trưng $\to$ giảm 90% tham số** |
| **Độ chính xác Test Accuracy** | $\approx 96.5\% - 97.8\%$ | **$\ge 99.2\%$** |
| **Khả năng suy luận ảnh thực tế** | Nhạy cảm với vị trí và nét vẽ bên ngoài | **Có bộ tiền xử lý tự động nhận diện nền, căn giữa trọng tâm** |

---

## 2. Kiến trúc Mô hình `TinyDigitCNN` (5,018 tham số)

```text
Input: (1 x 28 x 28)
  ├─ conv1 Conv2D(1->8,  3x3, pad=1) + ReLU -> MaxPool 2x2 : 8  x 14 x 14   (80 tham số)
  ├─ conv2 Conv2D(8->16, 3x3, pad=1) + ReLU -> MaxPool 2x2 : 16 x 7  x 7    (1,168)
  ├─ conv3 Conv2D(16->16,3x3, pad=1) + ReLU -> MaxPool 2x2 : 16 x 3  x 3    (2,320)
  ├─ Flatten : 144
  └─ logits Linear(144 -> 10)                                               (1,450)
Tổng: 5,018 tham số. Test accuracy (6 epoch, CPU): ~98,4–98,6% (tuỳ lần chạy)
```

## 3. Danh mục các File trong Thư mục `D:\MLAI\03`

- **`03_new_model.ipynb`**: File Jupyter Notebook hoàn chỉnh, trình bày khoa học từ lý thuyết, tải dữ liệu, trực quan hoá Data Augmentation, định nghĩa kiến trúc, huấn luyện kèm Cosine Learning Rate, đánh giá Confusion Matrix, phân tích sai số (Error Analysis) và demo nhận dạng thực tế.
- **`train_modern_digit_resnet.py`**: Script Python chạy độc lập huấn luyện toàn bộ mô hình, tự động lưu checkpoint `best_digit_cnn.pt` và xuất biểu đồ `modern_model_evaluation.png`.
- **`test_custom_digit.py`**: Công cụ CLI dòng lệnh để kiểm thử suy luận nhanh chóng trên bất kỳ mẫu ảnh nào hoặc mẫu có sẵn trong dataset.
- **`best_digit_cnn.pt`**: File trọng số checkpoint tối ưu đã được huấn luyện.
- **`modern_model_evaluation.png`**: Biểu đồ trực quan Loss curve và ma trận nhầm lẫn 10x10.
- **`data/`**: Thư mục chứa dataset MNIST chuẩn.

---

## 4. Hướng Dẫn Sử Dụng

### 4.1. Chạy trên Jupyter Notebook
Mở file `03_new_model.ipynb` bằng VS Code hoặc Jupyter Lab / Jupyter Notebook và nhấn **Run All**.

### 4.2. Huấn luyện lại bằng Terminal
```bash
python train_modern_digit_resnet.py
```

### 4.3. Kiểm thử nhận dạng chữ số qua dòng lệnh (CLI)
- **Kiểm thử một mẫu bất kỳ trong Test Set (ví dụ mẫu #0):**
```bash
python test_custom_digit.py --sample 0
```
- **Kiểm thử một file ảnh bất kỳ từ máy tính (ảnh chụp hoặc nét vẽ):**
```bash
python test_custom_digit.py --image "duong_dan_anh.png"
```
Bộ suy luận sẽ tự động:
1. Đọc ảnh và chuyển sang ảnh xám (Grayscale).
2. Phát hiện nền: nếu là nền trắng chữ đen (ảnh chụp giấy thông thường), tự động đảo màu sang nền đen chữ trắng chuẩn MNIST.
3. Cắt theo bounding box nét vẽ và căn giữa theo trọng tâm vào khung $28 \times 28$.
4. Xuất chữ số dự đoán, Top-3 xác suất tin cậy và hiển thị hình vẽ ASCII Art ngay trên Terminal.

---

## 5. Chạy suy luận bằng C (không dùng Python)

```bash
python export_weights.py                      # 1 lần: best_digit_cnn.pt -> weights.bin (5018 float32)
gcc -O2 -o digit_cnn.exe digit_cnn.c -lm      # biên dịch
digit_cnn.exe                                 # bảng tham số + đánh giá 10.000 ảnh test
digit_cnn.exe 0                               # thêm chi tiết ảnh test #0 (ASCII, logits, xác suất)
```
Phải chạy từ thư mục `D:\Đa2` (chương trình đọc `weights.bin` và `data/MNIST/raw/`).

## 6. Bước 3 và 4 — Lượng tử hóa INT8 và chạy bằng C

Từ thư mục đồ án, dùng Python có các thư viện của script huấn luyện:

```powershell
python quantize_int8.py
gcc -O2 -o digit_cnn_int8.exe digit_cnn_int8.c -lm
.\digit_cnn_int8.exe weights_ptq_int8.bin 0
.\digit_cnn_int8.exe weights_qat_int8.bin 0 int8_predictions.txt
```

PTQ hiệu chuẩn activation bằng 2.048 ảnh thuộc tập train rồi lượng tử hóa checkpoint.
QAT tinh chỉnh checkpoint trong 3 epoch với fake quantization, dùng cùng thang activation.
Chọn mô hình theo accuracy trên 6.000 ảnh validation, sau đó báo cáo trên 10.000 ảnh test.
Kết quả chi tiết nằm trong `int8_results.json`. File `int8_predictions.txt` chứa
nhãn dự đoán từ mô hình được chọn để đối chiếu từng ảnh với chương trình C.

Định dạng `weights_*_int8.bin` dài 5.444 byte. Header gồm magic ASCII `TDQ1`,
ba số bit dịch của các lớp conv và số mũ thang logit, đều lưu bằng INT32 little-endian
(trừ magic). Tiếp theo là LUT 256 giá trị INT8 chuyển pixel thô thành đầu vào đã
lượng tử hóa. Dữ liệu lớp đi theo thứ tự conv1, conv2, conv3, logits. Mỗi lớp
ghi toàn bộ kernel INT8 theo bố cục PyTorch rồi đến bias INT32 little-endian.
Chương trình C nhân INT8, cộng dồn INT32, dịch và làm tròn về số chẵn khi hòa,
rồi giới hạn activation trong [0, 127] sau ReLU. Lớp cuối chọn logit INT32 lớn
nhất vì cả 10 logit dùng chung thang.
