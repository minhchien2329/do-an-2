"""
Script kiểm thử suy luận nhanh cho chữ số viết tay:
Có thể chạy trực tiếp trên bất kỳ ảnh chữ số nào hoặc chỉ định mẫu test từ MNIST.
"""

import sys
import os
import argparse
import numpy as np
import torch
from torchvision import datasets
from PIL import Image

sys.stdout.reconfigure(encoding='utf-8')

# Import predictor từ train_modern_digit_resnet
from train_modern_digit_resnet import HandwrittenDigitPredictor, MODEL_SAVE_PATH, DATA_DIR

def render_ascii_digit(arr_28x28):
    """Vẽ chữ số 28x28 dạng ASCII Art trên terminal"""
    chars = " .:-=+*#%@"
    lines = []
    for row in arr_28x28:
        line = ""
        for val in row:
            idx = int((val / 255.0) * (len(chars) - 1))
            line += chars[idx] * 2
        lines.append(line)
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Nhận dạng chữ số viết tay bằng ModernDigitResNet")
    parser.add_argument("--image", type=str, default=None, help="Đường dẫn tới file ảnh (jpg/png)")
    parser.add_argument("--sample", type=int, default=0, help="Chỉ số mẫu trong Test Set của MNIST (mặc định: 0)")
    args = parser.parse_args()

    if not os.path.exists(MODEL_SAVE_PATH):
        print(f"[!] Không tìm thấy file trọng số: {MODEL_SAVE_PATH}")
        print(f"    Vui lòng chạy 'python train_modern_digit_resnet.py' trước để huấn luyện.")
        return

    predictor = HandwrittenDigitPredictor(MODEL_SAVE_PATH)
    true_label = None

    if args.image and os.path.exists(args.image):
        print(f"[*] Đang nhận dạng ảnh đầu vào: {args.image}")
        pil_img = Image.open(args.image)
    else:
        test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=False)
        sample_idx = max(0, min(args.sample, len(test_ds) - 1))
        pil_img, true_label = test_ds[sample_idx]
        print(f"[*] Sử dụng mẫu kiểm tra #{sample_idx} từ Test Set MNIST (Nhãn thực tế: {true_label})")

    res = predictor.predict(pil_img, top_k=3)
    pred_digit = res['predicted_digit']
    confidence = res['confidence']

    print("\n" + "=" * 50)
    print(f" KẾT QUẢ DỰ ĐOÁN: CHỮ SỐ  >>>  [ {pred_digit} ]  <<<")
    print(f" Độ tự tin (Confidence) : {confidence * 100:.2f}%")
    if true_label is not None:
        status = "CHÍNH XÁC (CORRECT)" if pred_digit == true_label else "SAI (INCORRECT)"
        print(f" Nhãn thực tế           : {true_label} -> {status}")
    print("=" * 50)

    print("\nTop 3 chữ số có xác suất cao nhất:")
    for digit, prob in res['top_k']:
        bar_len = int(prob * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"  Digit {digit}: [{bar}] {prob * 100:6.2f}%")

    print("\nHiển thị nét chữ sau khi căn giữa trọng tâm (28x28 ASCII):")
    print(render_ascii_digit(res['canvas_28x28']))

if __name__ == "__main__":
    main()
