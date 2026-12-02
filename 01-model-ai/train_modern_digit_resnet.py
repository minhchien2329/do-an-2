"""
Huấn luyện Mô hình Nhận dạng Chữ số Viết tay Hiện đại (Modern Digit ResNet)
Độc lập, hoàn chỉnh, không đi theo lối mòn các bài tập tuần tự của lab thực hành.
"""

import os
import sys
import time
import math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')

# Cấu hình thiết bị & hạt giống ngẫu nhiên (Reproducibility)
torch.manual_seed(42)
np.random.seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[*] Đang sử dụng thiết bị: {DEVICE}")

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(OUTPUT_DIR), "data")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_digit_cnn.pt")

# ==============================================================================
# 1. KIẾN TRÚC MÔ HÌNH HIỆN ĐẠI: ModernDigitResNet
# ==============================================================================

class TinyDigitCNN(nn.Module):
    """
    CNN nhỏ gọn (5,018 tham số) cho phân loại chữ số viết tay, theo mẫu của giảng viên:
      conv1 3x3 (1->8)   + ReLU -> MaxPool 2x2   : 28x28x8  -> 14x14x8
      conv2 3x3 (8->16)  + ReLU -> MaxPool 2x2   : 14x14x16 -> 7x7x16
      conv3 3x3 (16->16) + ReLU -> MaxPool 2x2   : 7x7x16   -> 3x3x16
      Flatten (144) -> Dense(10) (logits)
    Số tham số: 80 + 1168 + 2320 + 1450 = 5018.
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(16, 16, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.logits = nn.Linear(3 * 3 * 16, num_classes)

    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        x = self.pool3(torch.relu(self.conv3(x)))
        return self.logits(self.flatten(x))


# Giữ tên cũ để các module khác (test_custom_digit.py) vẫn import được
ModernDigitResNet = TinyDigitCNN



# ==============================================================================
# 2. DATA AUGMENTATION & DATA LOADERS
# ==============================================================================

def get_data_loaders(batch_size=128, val_ratio=0.1):
    # Chuẩn hoá MNIST theo mean và std của bộ dữ liệu
    mnist_mean = (0.1307,)
    mnist_std = (0.3081,)

    train_transform = transforms.Compose([
        transforms.RandomRotation(degrees=(-12, 12)),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mnist_mean, mnist_std)
    ])

    eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mnist_mean, mnist_std)
    ])

    full_train = datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=train_transform)
    test_dataset = datasets.MNIST(root=DATA_DIR, train=False, download=False, transform=eval_transform)

    # Phân chia train/val
    val_size = int(len(full_train) * val_ratio)
    train_size = len(full_train) - val_size
    train_subset, val_subset = random_split(
        full_train, [train_size, val_size], 
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)

    print(f"[*] Số lượng mẫu: Train={train_size}, Validation={val_size}, Test={len(test_dataset)}")
    return train_loader, val_loader, test_loader


# ==============================================================================
# 3. TRAINING & EVALUATION PIPELINE
# ==============================================================================

def train_epoch(model, loader, criterion, optimizer, scaler=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # Gradient clipping giúp huấn luyện ổn định
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total


def train_model(epochs=8, batch_size=128, lr=1e-3, weight_decay=1e-4):
    print("=" * 65)
    print(" BẮT ĐẦU HUẤN LUYỆN: TinyDigitCNN (Handwritten Digit Recognition)")
    print("=" * 65)

    train_loader, val_loader, test_loader = get_data_loaders(batch_size=batch_size)
    model = TinyDigitCNN(num_classes=10).to(DEVICE)
    
    # Tính số lượng tham số
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[*] Tổng số tham số có thể huấn luyện (Trainable Params): {total_params:,}")

    # Loss function với Label Smoothing nhẹ (0.05) giảm overconfidence
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    
    # Optimizer AdamW + Cosine Annealing Learning Rate
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': []
    }

    best_val_acc = 0.0

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        epoch_time = time.time() - t0
        curr_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch [{epoch:02d}/{epochs:02d}] ({epoch_time:.1f}s) | LR: {curr_lr:.6f} | "
              f"Train Loss: {train_loss:.4f} - Acc: {train_acc*100:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"    --> Đã lưu checkpoint mới tốt nhất (Val Acc: {val_acc*100:.2f}%)!")

    total_time = time.time() - start_time
    print(f"\n[*] Hoàn thành huấn luyện trong {total_time/60:.2f} phút. Best Val Acc: {best_val_acc*100:.2f}%")

    # Load lại checkpoint tốt nhất và kiểm tra trên Test Set
    print("\n" + "=" * 65)
    print(" ĐÁNH GIÁ TRÊN TẬP TEST ĐỘC LẬP (TEST SET)")
    print("=" * 65)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"[*] Kết quả Test Set: Loss = {test_loss:.4f} | Accuracy = {test_acc*100:.2f}%")

    return model, history, test_loader


# ==============================================================================
# 4. BÁO CÁO THỐNG KÊ CHI TIẾT (METRICS & CONFUSION MATRIX)
# ==============================================================================

def full_test_evaluation(model, test_loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.append(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    # Confusion matrix 10x10
    num_classes = 10
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t, p] += 1

    print("\n" + "=" * 65)
    print(" BẢNG CHỈ SỐ THEO TỪNG CHỮ SỐ (0 - 9)")
    print("=" * 65)
    print(f"{'Chữ số':<8}{'Precision (%)':<15}{'Recall (%)':<15}{'F1-Score (%)':<15}{'Số lượng':<10}")
    print("-" * 65)

    precisions = []
    recalls = []
    f1s = []

    for i in range(num_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        support = cm[i, :].sum()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

        print(f"Digit {i:<2} {prec*100:<15.2f}{rec*100:<15.2f}{f1*100:<15.2f}{support:<10}")

    print("-" * 65)
    print(f"{'Trung bình':<8}{np.mean(precisions)*100:<15.2f}{np.mean(recalls)*100:<15.2f}{np.mean(f1s)*100:<15.2f}{len(all_labels):<10}")
    print("=" * 65)

    return cm, all_labels, all_preds


def plot_learning_and_cm(history, cm):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Đồ thị huấn luyện (Loss & Accuracy)
    epochs_range = range(1, len(history['train_loss']) + 1)
    ax1 = axes[0]
    ax1.plot(epochs_range, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs_range, history['val_loss'], 'r--s', label='Val Loss', linewidth=2)
    ax1.set_title('Loss Curve qua các Epochs', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend()

    # Confusion matrix
    ax2 = axes[1]
    im = ax2.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax2.set_title('Confusion Matrix trên 10,000 ảnh Test', fontsize=12, fontweight='bold')
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    tick_marks = np.arange(10)
    ax2.set_xticks(tick_marks)
    ax2.set_yticks(tick_marks)
    ax2.set_xticklabels(tick_marks)
    ax2.set_yticklabels(tick_marks)
    ax2.set_xlabel('Predicted Label (Nhãn dự đoán)')
    ax2.set_ylabel('True Label (Nhãn thực tế)')

    # Hiển thị số lượng trong ô
    thresh = cm.max() / 2.
    for i in range(10):
        for j in range(10):
            val = cm[i, j]
            color = "white" if val > thresh else "black"
            fontweight = "bold" if i == j else "normal"
            ax2.text(j, i, format(val, 'd'),
                     ha="center", va="center",
                     color=color, fontsize=9, fontweight=fontweight)

    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "modern_model_evaluation.png")
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"[*] Đã lưu biểu đồ đánh giá: {chart_path}")


# ==============================================================================
# 5. MODULE INFERENCE NÂNG CAO CHO ẢNH BẤT KỲ (REAL-WORLD PREDICTION)
# ==============================================================================

class HandwrittenDigitPredictor:
    """
    Bộ suy luận nhận dạng chữ số viết tay:
    - Tiếp nhận ảnh từ đường dẫn hoặc numpy array / PIL Image.
    - Tự động nhận diện nền trắng/chữ đen và đảo màu thành nền đen/chữ trắng (chuẩn MNIST).
    - Tự động crop theo bounding box nét vẽ, giữ tỉ lệ aspect ratio, căn giữa về kích thước 28x28.
    - Chuẩn hoá mean/std và dự đoán Top-k xác suất.
    """
    def __init__(self, model_path=MODEL_SAVE_PATH, device=DEVICE):
        self.device = device
        self.model = TinyDigitCNN(num_classes=10).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.mean = 0.1307
        self.std = 0.3081

    def preprocess(self, pil_img):
        # Chuyển sang ảnh xám grayscale
        gray = pil_img.convert('L')
        arr = np.array(gray, dtype=np.float32)

        # Kiểm tra nền: nếu nền sáng chữ tối (nền trắng chữ đen), đảo ngược màu
        # MNIST chuẩn: nét chữ trắng (giá trị cao) trên nền đen (0)
        corners = [arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]
        if np.mean(corners) > 127:
            arr = 255.0 - arr

        # Cắt bounding box của nét vẽ
        threshold = 30
        mask = arr > threshold
        if np.any(mask):
            ymin, ymax = np.where(mask)[0].min(), np.where(mask)[0].max()
            xmin, xmax = np.where(mask)[1].min(), np.where(mask)[1].max()
            digit_crop = arr[ymin:ymax+1, xmin:xmax+1]
        else:
            digit_crop = arr

        # Resize vừa khít ô 20x20 giữ nguyên tỉ lệ
        h, w = digit_crop.shape
        if h > w:
            new_h = 20
            new_w = max(1, int(round((w / h) * 20)))
        else:
            new_w = 20
            new_h = max(1, int(round((h / w) * 20)))

        crop_pil = Image.fromarray(np.uint8(np.clip(digit_crop, 0, 255)))
        resized_pil = crop_pil.resize((new_w, new_h), Image.Resampling.BILINEAR)
        resized_arr = np.array(resized_pil, dtype=np.float32)

        # Dán vào khung 28x28 căn giữa
        canvas = np.zeros((28, 28), dtype=np.float32)
        y_offset = (28 - new_h) // 2
        x_offset = (28 - new_w) // 2
        canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized_arr

        # Chuẩn hoá sang tensor
        tensor = canvas / 255.0
        tensor = (tensor - self.mean) / self.std
        tensor = torch.tensor(tensor, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        return tensor, canvas

    def predict(self, pil_img, top_k=3):
        tensor, processed_canvas = self.preprocess(pil_img)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        top_indices = np.argsort(probs)[::-1][:top_k]
        top_results = [(int(idx), float(probs[idx])) for idx in top_indices]
        
        return {
            'predicted_digit': int(top_indices[0]),
            'confidence': float(probs[top_indices[0]]),
            'top_k': top_results,
            'all_probs': probs,
            'canvas_28x28': processed_canvas
        }


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    # Huấn luyện mô hình 6 epochs (CNN ~5K tham số)
    model, history, test_loader = train_model(epochs=6, batch_size=128, lr=1.2e-3)
    
    # Đánh giá chi tiết
    cm, all_labels, all_preds = full_test_evaluation(model, test_loader)
    plot_learning_and_cm(history, cm)

    # Thử nghiệm module suy luận thực tế với mẫu từ test set
    print("\n" + "=" * 65)
    print(" KIỂM THỬ SUY LUẬN TRÊN MẪU ẢNH THỰC TẾ (INFERENCE TEST)")
    print("=" * 65)
    predictor = HandwrittenDigitPredictor(MODEL_SAVE_PATH)
    
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=False)
    for sample_idx in [0, 1, 2, 3, 4]:
        raw_img, label = test_ds[sample_idx]
        res = predictor.predict(raw_img)
        print(f"Ảnh #{sample_idx} -> Nhãn thật: {label} | Dự đoán: {res['predicted_digit']} (Độ tự tin: {res['confidence']*100:.2f}%)")
        print(f"         Top-3: {res['top_k']}")
