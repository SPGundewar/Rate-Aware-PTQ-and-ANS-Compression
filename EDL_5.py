#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 13:30:13 2026

@author: sohamgundewar
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, time, json
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm
import constriction

# ---------- CONFIG ----------
IMAGENET_VAL_DIR = r"/Users/sohamgundewar/Desktop/scratch ML Models/scratch ML Models/datasets/imagenet_hf/val"
DEVICE = "cpu"

EVAL_BATCH_SIZE = 128
CALIB_BATCH_SIZE = 32
NUM_CALIB_BATCHES = 4

# Layerwise alpha grid for activation-aware scale selection
SCALE_MULTIPLIERS = [0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5]

# Keep these layers in INT8 (weight-only), all others INT4
INT8_KEYS = {"conv1.weight", "fc.weight"}

# ---------- Data ----------
def build_loader(data_root, batch_size=128, workers=4):
    tfm = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    root = data_root
    if os.path.isdir(os.path.join(root, "val")):
        root = os.path.join(root, "val")
    ds = torchvision.datasets.ImageFolder(root, transform=tfm)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=False)

@torch.no_grad()
def evaluate_top1_top5(model, loader, device):
    model.eval()
    top1 = top5 = total = 0
    for images, targets in tqdm(loader, desc="eval"):
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        _, pred = logits.topk(5, dim=1)
        total += targets.size(0)
        top1 += (pred[:, 0] == targets).sum().item()
        top5 += pred.eq(targets[:, None]).any(dim=1).sum().item()
    return 100.0 * top1 / total, 100.0 * top5 / total

def state_dict_size_mb(state_dict) -> float:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return len(buf.getvalue()) / (1024 * 1024)

# ---------- Packing ----------
def pack_nibbles(u0_15: np.ndarray) -> bytes:
    flat = u0_15.reshape(-1).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)], axis=0)
    low = flat[0::2] & 0x0F
    high = (flat[1::2] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return packed.tobytes()

# ---------- Quantization helpers ----------
# INT4: symmetric per-channel scale, q in [-7,7], stored as u in [0..15] via (q+8)
def quantize_int4_per_outchannel(w: torch.Tensor, scales: np.ndarray):
    wf = w.detach().float().cpu()
    out = wf.shape[0]
    flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()

    q = np.round(flat / scales[:, None])
    q = np.clip(q, -7, 7).astype(np.int16)
    u = (q + 8).astype(np.uint8)  # 0..15
    return u.reshape(wf.shape)

def base_scales_int4(w: torch.Tensor) -> np.ndarray:
    wf = w.detach().float().cpu()
    out = wf.shape[0]
    flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()
    max_abs = np.max(np.abs(flat), axis=1)
    max_abs = np.maximum(max_abs, 1e-8)
    return (max_abs / 7.0).astype(np.float32)

def dequantize_int4_per_outchannel(u0_15: np.ndarray, scales: np.ndarray, shape):
    out = shape[0]
    q = u0_15.astype(np.int16) - 8
    q = q.reshape(out, -1).astype(np.float32)
    w = (q * scales[:, None]).reshape(shape)
    return torch.from_numpy(w)

# INT8: symmetric per-channel scale, q in [-127,127], stored as u in [0..255] via (q+128)
def quantize_int8_per_outchannel(w: torch.Tensor, scales: np.ndarray):
    wf = w.detach().float().cpu()
    out = wf.shape[0]
    flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()

    q = np.round(flat / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int16)
    u = (q + 128).astype(np.uint8)  # 0..255
    return u.reshape(wf.shape)

def base_scales_int8(w: torch.Tensor) -> np.ndarray:
    wf = w.detach().float().cpu()
    out = wf.shape[0]
    flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()
    max_abs = np.max(np.abs(flat), axis=1)
    max_abs = np.maximum(max_abs, 1e-8)
    return (max_abs / 127.0).astype(np.float32)

def dequantize_int8_per_outchannel(u0_255: np.ndarray, scales: np.ndarray, shape):
    out = shape[0]
    q = u0_255.astype(np.int16) - 128
    q = q.reshape(out, -1).astype(np.float32)
    w = (q * scales[:, None]).reshape(shape)
    return torch.from_numpy(w)

# ---------- ANS coding ----------
def ans_compress_symbols(symbols: np.ndarray, alphabet_size: int):
    symbols = symbols.astype(np.int32).reshape(-1)
    counts = np.bincount(symbols, minlength=alphabet_size).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    probs = np.maximum(probs, 1e-12)
    probs = probs / probs.sum()
    probs_f32 = probs.astype(np.float32)

    model = constriction.stream.model.Categorical(probs_f32, perfect=False)
    coder = constriction.stream.stack.AnsCoder()
    coder.encode_reverse(symbols, model)
    compressed = coder.get_compressed().astype(np.uint32)

    return compressed.nbytes, probs_f32.nbytes

# ---------- Calibration: capture one input tensor per module ----------
def collect_one_input_per_module(model, calib_loader):
    inputs = {}
    handles = []

    def hook_fn(name):
        def _hook(module, inp, out):
            if name not in inputs:
                inputs[name] = inp[0].detach().cpu()
        return _hook

    for name, m in model.named_modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            handles.append(m.register_forward_hook(hook_fn(name)))

    model.eval()
    with torch.no_grad():
        for i, (images, _) in enumerate(calib_loader):
            images = images.to(DEVICE)
            _ = model(images)
            if i + 1 >= NUM_CALIB_BATCHES:
                break

    for h in handles:
        h.remove()

    return inputs

@torch.no_grad()
def choose_alpha_for_layer(module, w_fp32: torch.Tensor, x_in: torch.Tensor, base_scales: np.ndarray,
                          multipliers, bitwidth: int):
    """
    GPTQ-inspired: choose a layerwise multiplier alpha that minimizes layer output MSE on calibration inputs.
    bitwidth: 4 or 8
    """
    module.eval()
    x = x_in.to(DEVICE)
    y_ref = module(x).detach().cpu()

    best_alpha, best_mse = 1.0, float("inf")
    w_shape = tuple(w_fp32.shape)

    for alpha in multipliers:
        scales = (base_scales * alpha).astype(np.float32)

        if bitwidth == 4:
            u = quantize_int4_per_outchannel(w_fp32, scales)
            w_deq = dequantize_int4_per_outchannel(u, scales, w_shape)
        else:
            u = quantize_int8_per_outchannel(w_fp32, scales)
            w_deq = dequantize_int8_per_outchannel(u, scales, w_shape)

        orig = module.weight.data
        module.weight.data = w_deq.to(orig.dtype)
        y_q = module(x).detach().cpu()
        module.weight.data = orig

        mse = torch.mean((y_ref - y_q) ** 2).item()
        if mse < best_mse:
            best_mse, best_alpha = mse, alpha

    return best_alpha, best_mse

# ---------- Main ----------
def main():
    assert os.path.isdir(IMAGENET_VAL_DIR), f"Bad IMAGENET_VAL_DIR: {IMAGENET_VAL_DIR}"

    eval_loader = build_loader(IMAGENET_VAL_DIR, batch_size=EVAL_BATCH_SIZE, workers=4)
    calib_loader = build_loader(IMAGENET_VAL_DIR, batch_size=CALIB_BATCH_SIZE, workers=2)

    fp32 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(DEVICE)
    fp32.eval()
    fp32_size_mb = state_dict_size_mb(fp32.state_dict())

    print("Collecting calibration activations...")
    layer_inputs = collect_one_input_per_module(fp32, calib_loader)
    print(f"Captured inputs for {len(layer_inputs)} layers.")

    module_map = dict(fp32.named_modules())
    sd = fp32.state_dict()
    reconstructed = {}

    total_packed_or_raw_bytes = 0
    total_ans_bytes = 0
    total_metadata_bytes = 0

    print("Applying mixed-precision GPTQ-inspired quantization (INT4 most layers, INT8 conv1/fc) + ANS...")
    for k, v in tqdm(sd.items(), desc="quantize"):
        if torch.is_tensor(v) and v.dtype.is_floating_point and v.ndim >= 2:
            mod_name = k.replace(".weight", "")
            m = module_map.get(mod_name, None)
            x_in = layer_inputs.get(mod_name, None)

            # Decide bitwidth for this weight tensor
            bitwidth = 8 if k in INT8_KEYS else 4
            w_shape = tuple(v.shape)

            if bitwidth == 4:
                base_scales = base_scales_int4(v)
            else:
                base_scales = base_scales_int8(v)

            if (m is not None) and (x_in is not None):
                alpha, _ = choose_alpha_for_layer(m, v, x_in, base_scales, SCALE_MULTIPLIERS, bitwidth)
                scales = (base_scales * alpha).astype(np.float32)
            else:
                scales = base_scales

            if bitwidth == 4:
                u = quantize_int4_per_outchannel(v, scales)  # 0..15
                # packed storage (2 weights/byte)
                packed = pack_nibbles(u)
                total_packed_or_raw_bytes += len(packed)
                # ANS coding
                ans_bytes, probs_bytes = ans_compress_symbols(u.reshape(-1), alphabet_size=16)
                total_ans_bytes += ans_bytes
                total_metadata_bytes += probs_bytes + scales.nbytes
                # reconstruct for eval
                reconstructed[k] = dequantize_int4_per_outchannel(u, scales, w_shape)

            else:
                u = quantize_int8_per_outchannel(v, scales)  # 0..255
                # raw storage (1 weight/byte)
                raw = u.astype(np.uint8).tobytes()
                total_packed_or_raw_bytes += len(raw)
                ans_bytes, probs_bytes = ans_compress_symbols(u.reshape(-1), alphabet_size=256)
                total_ans_bytes += ans_bytes
                total_metadata_bytes += probs_bytes + scales.nbytes
                reconstructed[k] = dequantize_int8_per_outchannel(u, scales, w_shape)

        else:
            reconstructed[k] = v.detach().cpu()

    q_model = torchvision.models.resnet18(weights=None).to(DEVICE)
    q_model.load_state_dict(reconstructed, strict=True)
    q_model.eval()

    t0 = time.time()
    top1, top5 = evaluate_top1_top5(q_model, eval_loader, DEVICE)
    t1 = time.time()

    model_size_mb = (total_packed_or_raw_bytes + total_metadata_bytes) / (1024 * 1024)
    compressed_size_mb = (total_ans_bytes + total_metadata_bytes) / (1024 * 1024)
    cr = fp32_size_mb / compressed_size_mb

    out = {
        "method": "GPTQ_STYLE_MIXED_INT4_INT8 + ANS",
        "int8_layers": sorted(list(INT8_KEYS)),
        "model": "ResNet-18",
        "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
        "top1": top1,
        "top5": top5,
        "fp32_size_mb": fp32_size_mb,
        "model_size_mb_packed_or_raw": model_size_mb,
        "compressed_size_mb_ans": compressed_size_mb,
        "cr_vs_fp32": cr,
        "eval_seconds": (t1 - t0),
        "calib_batches": NUM_CALIB_BATCHES,
        "calib_batch_size": CALIB_BATCH_SIZE,
        "scale_multipliers_tested": SCALE_MULTIPLIERS,
        "notes": "conv1/fc quantized to INT8 per-channel; all other conv/linear INT4 per-channel with GPTQ-inspired activation-aware alpha search; ANS coding per-tensor."
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()