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

# GPTQ-inspired search: scale multiplier grid
SCALE_MULTIPLIERS = [0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.5]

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

# ---------- INT8 quant helpers ----------
# symmetric INT8 per-channel: q in [-127,127], stored as u in [0..255] via (q+128)

def quantize_per_outchannel_int8(w: torch.Tensor):
    """
    Returns:
      u: uint8 array in [0..255], same shape as w
      scales: float32 per output channel (shape [out])
    Supports conv (4D) and linear (2D).
    """
    wf = w.detach().float().cpu()
    if wf.ndim == 4:
        out = wf.shape[0]
        flat = wf.view(out, -1).numpy()
    elif wf.ndim == 2:
        out = wf.shape[0]
        flat = wf.numpy()
    else:
        raise ValueError("Expected conv(4D) or linear(2D) weights")

    max_abs = np.max(np.abs(flat), axis=1)
    max_abs = np.maximum(max_abs, 1e-8)
    scales = (max_abs / 127.0).astype(np.float32)  # base per-channel scales

    q = np.round(flat / scales[:, None])
    q = np.clip(q, -127, 127).astype(np.int16)
    u = (q + 128).astype(np.uint8)  # 0..255

    u = u.reshape(wf.shape)
    return u, scales

def dequantize_per_outchannel_int8(u0_255: np.ndarray, scales: np.ndarray, shape):
    out = shape[0]
    q = u0_255.astype(np.int16) - 128
    q = q.reshape(out, -1).astype(np.float32)
    w = (q * scales[:, None]).reshape(shape)
    return torch.from_numpy(w)

# ---------- ANS coding (alphabet 256) ----------
def ans_compress_symbols_256(symbols_0_255: np.ndarray):
    symbols = symbols_0_255.astype(np.int32).reshape(-1)
    alphabet = 256

    counts = np.bincount(symbols, minlength=alphabet).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    probs = np.maximum(probs, 1e-12)
    probs = probs / probs.sum()
    probs_f32 = probs.astype(np.float32)

    model = constriction.stream.model.Categorical(probs_f32, perfect=False)
    coder = constriction.stream.stack.AnsCoder()
    coder.encode_reverse(symbols, model)
    compressed = coder.get_compressed().astype(np.uint32)

    return compressed.nbytes, probs_f32.nbytes

# ---------- GPTQ-inspired: activation-aware scale selection ----------
@torch.no_grad()
def choose_scale_multiplier_for_layer_int8(module, w_fp32: torch.Tensor, x_in: torch.Tensor, base_scales: np.ndarray, multipliers):
    """
    Lightweight GPTQ-style: choose a layerwise multiplier alpha that minimizes layer output MSE
    on calibration activations. (No Hessian inversion, but activation-aware.)
    """
    module.eval()
    x = x_in.to(DEVICE)

    y_ref = module(x).detach().cpu()
    best_alpha = 1.0
    best_mse = float("inf")

    w_shape = tuple(w_fp32.shape)

    for alpha in multipliers:
        scales = (base_scales * alpha).astype(np.float32)

        wf = w_fp32.detach().float().cpu()
        out = wf.shape[0]
        flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()

        q = np.round(flat / scales[:, None])
        q = np.clip(q, -127, 127).astype(np.int16)
        u = (q + 128).astype(np.uint8).reshape(w_shape)
        w_deq = dequantize_per_outchannel_int8(u, scales, w_shape)

        orig = module.weight.data
        module.weight.data = w_deq.to(orig.dtype)

        y_q = module(x).detach().cpu()
        mse = torch.mean((y_ref - y_q) ** 2).item()

        module.weight.data = orig

        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    return best_alpha, best_mse

# ---------- Collect calibration inputs ----------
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

# ---------- Main pipeline ----------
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

    sd = fp32.state_dict()
    reconstructed = {}
    total_raw_bytes = 0
    total_ans_bytes = 0
    total_metadata_bytes = 0

    module_map = dict(fp32.named_modules())

    print("Applying GPTQ-inspired activation-aware INT8 quantization (per-layer scale multiplier search) + ANS...")
    for k, v in tqdm(sd.items(), desc="quantize"):
        if torch.is_tensor(v) and v.dtype.is_floating_point and v.ndim >= 2:
            mod_name = k.replace(".weight", "")
            if mod_name not in module_map:
                u, scales = quantize_per_outchannel_int8(v)
            else:
                m = module_map[mod_name]
                if mod_name in layer_inputs:
                    u_base, base_scales = quantize_per_outchannel_int8(v)
                    alpha, mse = choose_scale_multiplier_for_layer_int8(
                        m, v, layer_inputs[mod_name], base_scales, SCALE_MULTIPLIERS
                    )
                    scales = (base_scales * alpha).astype(np.float32)

                    wf = v.detach().float().cpu()
                    out = wf.shape[0]
                    flat = wf.view(out, -1).numpy() if wf.ndim == 4 else wf.numpy()
                    q = np.round(flat / scales[:, None])
                    q = np.clip(q, -127, 127).astype(np.int16)
                    u = (q + 128).astype(np.uint8).reshape(tuple(v.shape))
                else:
                    u, scales = quantize_per_outchannel_int8(v)

            # Raw INT8 storage (1 byte per symbol)
            total_raw_bytes += int(u.size)

            # ANS compress
            ans_bytes, probs_bytes = ans_compress_symbols_256(u.reshape(-1))
            total_ans_bytes += ans_bytes

            # metadata: probs table + scales
            total_metadata_bytes += probs_bytes + scales.nbytes

            # reconstruct weights for eval
            reconstructed[k] = dequantize_per_outchannel_int8(u, scales, tuple(v.shape))
        else:
            reconstructed[k] = v.detach().cpu()

    q_model = torchvision.models.resnet18(weights=None).to(DEVICE)
    q_model.load_state_dict(reconstructed, strict=True)
    q_model.eval()

    t0 = time.time()
    top1, top5 = evaluate_top1_top5(q_model, eval_loader, DEVICE)
    t1 = time.time()

    model_size_mb = (total_raw_bytes + total_metadata_bytes) / (1024 * 1024)
    compressed_size_mb = (total_ans_bytes + total_metadata_bytes) / (1024 * 1024)
    cr = fp32_size_mb / compressed_size_mb

    out = {
        "method": "GPTQ_STYLE_INT8_PER_CHANNEL_SCALE_SEARCH + ANS",
        "model": "ResNet-18",
        "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
        "top1": top1,
        "top5": top5,
        "fp32_size_mb": fp32_size_mb,
        "model_size_mb_raw_mb": model_size_mb,
        "compressed_size_mb_ans": compressed_size_mb,
        "cr_vs_fp32": cr,
        "eval_seconds": (t1 - t0),
        "calib_batches": NUM_CALIB_BATCHES,
        "calib_batch_size": CALIB_BATCH_SIZE,
        "scale_multipliers_tested": SCALE_MULTIPLIERS,
        "notes": "GPTQ-inspired activation-aware scale multiplier search per layer. INT8 per-channel. ANS over 256-symbol stream. Metadata includes scales + prob tables."
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()