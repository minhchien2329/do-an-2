"""
Xuất trọng số của TinyDigitCNN (best_digit_cnn.pt) ra file nhị phân weights.bin
để chương trình C (digit_cnn.c) đọc. Chạy MỘT lần sau khi train xong.

Định dạng weights.bin: float32 little-endian, nối liền theo thứ tự
  conv1.weight(8*1*3*3) conv1.bias(8)
  conv2.weight(16*8*3*3) conv2.bias(16)
  conv3.weight(16*16*3*3) conv3.bias(16)
  logits.weight(10*144) logits.bias(10)
Tổng 5018 số float = 20.072 byte.
"""
import os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
state = torch.load(os.path.join(HERE, "..", "01-model-ai", "best_digit_cnn.pt"), map_location="cpu", weights_only=True)

order = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias",
         "conv3.weight", "conv3.bias", "logits.weight", "logits.bias"]
flat = np.concatenate([state[k].numpy().astype("<f4").ravel() for k in order])
assert flat.size == 5018, flat.size

out = os.path.join(HERE, "weights.bin")
flat.tofile(out)
print(f"Đã ghi {flat.size} tham số ({flat.nbytes} byte) -> {out}")
