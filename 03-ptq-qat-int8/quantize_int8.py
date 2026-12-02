"""Compare PTQ and QAT with the same signed INT8 inference format."""

import argparse
import json
from pathlib import Path
import struct

import numpy as np
import torch
import torch.nn.functional as F

import sys

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT.parent / "01-model-ai"
sys.path.insert(0, str(MODEL_DIR))
from train_modern_digit_resnet import TinyDigitCNN
LAYERS = ("conv1", "conv2", "conv3", "logits")


def mnist(split):
    folder = ROOT.parent / "data/MNIST/raw"
    images = np.fromfile(folder / f"{split}-images-idx3-ubyte", np.uint8, offset=16)
    labels = np.fromfile(folder / f"{split}-labels-idx1-ubyte", np.uint8, offset=8)
    x = torch.from_numpy(images.reshape(-1, 1, 28, 28)).float()
    return (x / 255 - 0.1307) / 0.3081, torch.from_numpy(labels).long()


def exponent(x):
    # Round the scale up to a power of two so C/RTL can requantize by shifting.
    return int(np.ceil(np.log2(max(x.detach().abs().max().item(), 1e-8) / 127)))


def quant(x, exp):
    return (x / 2.0**exp).round().clamp(-127, 127)


def fake(x, exp):
    return torch.fake_quantize_per_tensor_affine(x, 2.0**exp, 0, -127, 127)


def layer_op(x, w, b, index):
    if index == 3:
        return F.linear(x.flatten(1), w, b)
    return F.max_pool2d(F.conv2d(x, w, b, padding=1).relu(), 2)


@torch.no_grad()
def calibrate(model, images):
    scales = [exponent(images)]
    for index, name in enumerate(LAYERS[:-1]):
        layer = getattr(model, name)
        images = layer_op(images, layer.weight, layer.bias, index)
        scales.append(exponent(images))
    return scales


def pack(model, scales):
    layers = []
    for i, name in enumerate(LAYERS):
        layer = getattr(model, name)
        w_exp = exponent(layer.weight)
        acc_exp = scales[i] + w_exp
        bias = (layer.bias.detach() / 2.0**acc_exp).round()
        bound = layer.weight[0].numel() * 127**2
        if bias.abs().max().item() + bound >= 2**24:
            raise ValueError("Accumulator exceeds exact integer range of the reference")
        shift = scales[i + 1] - acc_exp if i < 3 else 0
        if not 0 <= shift <= 30:
            raise ValueError(f"Unsupported requantization shift: {shift}")
        layers.append((quant(layer.weight.detach(), w_exp), bias, shift, acc_exp))
    return layers


def integer_forward(x, scales, layers):
    # Float tensors carry exact integer values here; pack() bounds each sum.
    x = quant(x, scales[0])
    for i, (weight, bias, shift, _) in enumerate(layers):
        x = layer_op(x, weight, bias, i)
        if i < 3:
            x = (x / 2**shift).round().clamp(0, 127)
    return x


def qat_forward(x, model, scales):
    x = fake(x, scales[0])
    for i, name in enumerate(LAYERS):
        layer = getattr(model, name)
        exp = exponent(layer.weight)
        bias_scale = 2.0 ** (scales[i] + exp)
        bias = layer.bias + ((layer.bias / bias_scale).round() * bias_scale - layer.bias).detach()
        x = layer_op(x, fake(layer.weight, exp), bias, i)
        if i < 3:
            x = fake(x, scales[i + 1])
    return x


@torch.no_grad()
def evaluate(predict, x, y):
    predictions = torch.cat([predict(batch).argmax(1) for batch in x.split(256)])
    return int((predictions == y).sum()), predictions


def export(path, scales, layers):
    # Input LUT encodes MNIST normalization and input quantization for raw bytes.
    lut = quant((torch.arange(256).float() / 255 - 0.1307) / 0.3081, scales[0])
    with path.open("wb") as out:
        out.write(struct.pack("<4s4i", b"TDQ1", *(layer[2] for layer in layers[:3]), layers[3][3]))
        out.write(lut.numpy().astype("i1").tobytes())
        for weight, bias, _, _ in layers:
            out.write(weight.numpy().astype("i1").tobytes())
            out.write(bias.numpy().astype("<i4").tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    x, y = mnist("train")
    test_x, test_y = mnist("t10k")
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(42))
    train, val = order[:54000], order[54000:]
    model = TinyDigitCNN()
    model.load_state_dict(torch.load(MODEL_DIR / "best_digit_cnn.pt", map_location="cpu", weights_only=True))
    fp32, _ = evaluate(model, test_x, test_y)
    scales = calibrate(model, x[train[:2048]])
    ptq = pack(model, scales)
    ptq_val, _ = evaluate(lambda a: integer_forward(a, scales, ptq), x[val], y[val])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0002)
    best_val = -1
    for epoch in range(args.epochs):
        for batch in train[torch.randperm(len(train))].split(128):
            optimizer.zero_grad()
            F.cross_entropy(qat_forward(x[batch], model, scales), y[batch]).backward()
            optimizer.step()
        candidate = pack(model, scales)
        score, _ = evaluate(lambda a: integer_forward(a, scales, candidate), x[val], y[val])
        print(f"QAT epoch {epoch + 1}: validation {score}/{len(val)}", flush=True)
        if score > best_val:
            best_val, qat = score, candidate
    selected = "qat" if best_val >= ptq_val else "ptq"
    results = {"fp32_test_correct": fp32, "test_count": len(test_y),
               "validation_count": len(val), "selected": selected}
    for name, layers, val_score in (("ptq", ptq, ptq_val), ("qat", qat, best_val)):
        correct, predictions = evaluate(lambda a: integer_forward(a, scales, layers), test_x, test_y)
        export(ROOT / f"weights_{name}_int8.bin", scales, layers)
        results[name] = {"validation_correct": val_score, "test_correct": correct}
        if name == selected:
            (ROOT / "int8_predictions.txt").write_text(
                "".join(f"{i}\n" for i in predictions.tolist()), encoding="ascii")
    (ROOT / "int8_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="ascii")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
