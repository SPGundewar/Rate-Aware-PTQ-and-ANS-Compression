# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# Created on Sun Mar 22 19:59:00 2026

# @author: sohamgundewar
# """

# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# import os, io, time, json, math
# import numpy as np
# import torch
# import torchvision
# from torchvision import transforms
# from torch.utils.data import DataLoader
# from tqdm import tqdm

# IMAGENET_VAL_DIR = r"/Users/sohamgundewar/Desktop/scratch ML Models/scratch ML Models/datasets/imagenet_hf/val"

# # --------- Eval helpers ---------
# @torch.no_grad()
# def evaluate_top1_top5(model, loader, device):
#     model.eval()
#     top1 = 0
#     top5 = 0
#     total = 0
#     for images, targets in tqdm(loader, desc="eval"):
#         images = images.to(device, non_blocking=True)
#         targets = targets.to(device, non_blocking=True)
#         logits = model(images)
#         _, pred = logits.topk(5, dim=1)
#         total += targets.size(0)
#         top1 += (pred[:, 0] == targets).sum().item()
#         top5 += pred.eq(targets[:, None]).any(dim=1).sum().item()
#     return 100.0 * top1 / total, 100.0 * top5 / total

# def build_imagenet_val_loader(data_root, batch_size=128, workers=4):
#     tfm = transforms.Compose([
#         transforms.Resize(256),
#         transforms.CenterCrop(224),
#         transforms.ToTensor(),
#         transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
#     ])
#     root = data_root
#     if os.path.isdir(os.path.join(root, "val")):
#         root = os.path.join(root, "val")
#     ds = torchvision.datasets.ImageFolder(root, transform=tfm)
#     return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())

# def state_dict_size_mb(state_dict) -> float:
#     buf = io.BytesIO()
#     torch.save(state_dict, buf)
#     return len(buf.getvalue()) / (1024 * 1024)

# # --------- INT4 quantization helpers ---------
# # Symmetric per-tensor INT4: q in [-7, 7] (4-bit signed)
# # Store as unsigned nibble in [0,15] via (q + 8)
# def quantize_tensor_int4_symmetric(w: torch.Tensor):
#     w = w.detach().float().cpu()
#     max_abs = w.abs().max().item()
#     if max_abs < 1e-8:
#         scale = 1.0
#     else:
#         scale = max_abs / 7.0  # map [-max_abs, max_abs] -> [-7,7]
#     q = torch.clamp(torch.round(w / scale), -7, 7).to(torch.int16)  # int16 for safety
#     # pack as unsigned nibble
#     u = (q + 8).to(torch.uint8).numpy()  # values 1..15 etc
#     return u, scale

# def pack_nibbles(u8_vals_0_15: np.ndarray) -> bytes:
#     # Packs two 4-bit values into one byte: low nibble + high nibble
#     flat = u8_vals_0_15.reshape(-1)
#     if flat.size % 2 == 1:
#         flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)], axis=0)
#     low = flat[0::2] & 0x0F
#     high = (flat[1::2] & 0x0F) << 4
#     packed = (low | high).astype(np.uint8)
#     return packed.tobytes(), flat.size  # return padded length too

# def unpack_nibbles(packed_bytes: bytes, original_count: int) -> np.ndarray:
#     b = np.frombuffer(packed_bytes, dtype=np.uint8)
#     low = b & 0x0F
#     high = (b >> 4) & 0x0F
#     out = np.empty(b.size * 2, dtype=np.uint8)
#     out[0::2] = low
#     out[1::2] = high
#     return out[:original_count]

# def dequantize_int4(u8_vals_0_15: np.ndarray, scale: float, shape) -> torch.Tensor:
#     # u8 0..15 -> signed q -8..7
#     q = u8_vals_0_15.astype(np.int16) - 8
#     w = (q.astype(np.float32) * scale).reshape(shape)
#     return torch.from_numpy(w)

# def quantize_state_dict_int4_weightonly(state_dict: dict):
#     """
#     Returns:
#       packed_store: dict with packed bytes + metadata per tensor
#       approx_model_bytes: estimated storage bytes (packed weights + scales)
#       reconstructed_state_dict: FP32 tensors reconstructed from INT4 (for running eval)
#     """
#     packed_store = {}
#     reconstructed = {}
#     total_bytes = 0

#     for k, v in state_dict.items():
#         # Quantize only weight tensors of conv/fc layers (ndim>=2 and floating)
#         if torch.is_tensor(v) and v.dtype.is_floating_point and v.ndim >= 2 and "weight" in k:
#             u, scale = quantize_tensor_int4_symmetric(v)
#             packed_bytes, padded_count = pack_nibbles(u)
#             packed_store[k] = {
#                 "shape": tuple(v.shape),
#                 "scale": float(scale),
#                 "padded_count": int(padded_count),
#                 "packed": packed_bytes,
#             }
#             # bytes: packed weights + scale (float32)
#             total_bytes += len(packed_bytes) + 4

#             # reconstruct fp32 weights for actual forward pass
#             u_rec = unpack_nibbles(packed_bytes, padded_count)
#             u_rec = u_rec[:u.size]  # remove pad if any
#             reconstructed[k] = dequantize_int4(u_rec, scale, v.shape)
#         else:
#             # keep everything else as-is (biases, bn params, running stats)
#             reconstructed[k] = v.detach().cpu()

#     return packed_store, total_bytes, reconstructed

# def main():
#     assert IMAGENET_VAL_DIR and os.path.isdir(IMAGENET_VAL_DIR), f"Bad IMAGENET_VAL_DIR: {IMAGENET_VAL_DIR}"
#     device = "cpu"  # you're on M3, keep it simple & stable

#     loader = build_imagenet_val_loader(IMAGENET_VAL_DIR, batch_size=128, workers=4)

#     # FP32 model
#     fp32 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device)
#     fp32.eval()
#     fp32_size_mb = state_dict_size_mb(fp32.state_dict())

#     # INT4 weight-only quantize (for storage) + reconstruct weights (for running)
#     packed_store, total_bytes, reconstructed_sd = quantize_state_dict_int4_weightonly(fp32.state_dict())

#     # Load reconstructed fp32 weights into a fresh model for evaluation
#     int4_model = torchvision.models.resnet18(weights=None).to(device)
#     int4_model.load_state_dict(reconstructed_sd, strict=True)
#     int4_model.eval()

#     t0 = time.time()
#     top1, top5 = evaluate_top1_top5(int4_model, loader, device)
#     t1 = time.time()

#     model_size_mb = total_bytes / (1024 * 1024)
#     compressed_size_mb = model_size_mb  # no ANS yet
#     cr = fp32_size_mb / compressed_size_mb

#     out = {
#         "baseline": "PTQ_INT4_WEIGHT_ONLY",
#         "model": "ResNet-18",
#         "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
#         "top1": top1,
#         "top5": top5,
#         "fp32_size_mb": fp32_size_mb,
#         "model_size_mb": model_size_mb,
#         "compressed_size_mb": compressed_size_mb,
#         "cr_vs_fp32": cr,
#         "eval_seconds": (t1 - t0),
#         "device": device,
#         "notes": "Weights stored as packed INT4 (2 weights/byte) + per-tensor scale; inference uses reconstructed FP32 weights (weight-only PTQ baseline)."
#     }
#     print(json.dumps(out, indent=2))

# if __name__ == "__main__":
#     main()



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, time, json
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

IMAGENET_VAL_DIR = r"/Users/sohamgundewar/Desktop/scratch ML Models/scratch ML Models/datasets/imagenet_hf/val"

# ---------------- Eval helpers ----------------
@torch.no_grad()
def evaluate_top1_top5(model, loader, device):
    model.eval()
    top1 = 0
    top5 = 0
    total = 0
    for images, targets in tqdm(loader, desc="eval"):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        _, pred = logits.topk(5, dim=1)
        total += targets.size(0)
        top1 += (pred[:, 0] == targets).sum().item()
        top5 += pred.eq(targets[:, None]).any(dim=1).sum().item()
    return 100.0 * top1 / total, 100.0 * top5 / total

def build_imagenet_val_loader(data_root, batch_size=128, workers=4):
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
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=torch.cuda.is_available())

def state_dict_size_mb(state_dict) -> float:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return len(buf.getvalue()) / (1024 * 1024)

# ---------------- Packing helpers ----------------
def pack_nibbles(u0_15: np.ndarray) -> bytes:
    flat = u0_15.reshape(-1).astype(np.uint8)
    if flat.size % 2 == 1:
        flat = np.concatenate([flat, np.zeros(1, dtype=np.uint8)], axis=0)
    low = flat[0::2] & 0x0F
    high = (flat[1::2] & 0x0F) << 4
    packed = (low | high).astype(np.uint8)
    return packed.tobytes()

def unpack_nibbles(packed_bytes: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(packed_bytes, dtype=np.uint8)
    low = b & 0x0F
    high = (b >> 4) & 0x0F
    out = np.empty(b.size * 2, dtype=np.uint8)
    out[0::2] = low
    out[1::2] = high
    return out[:count]

# ---------------- INT4 per-channel quantization ----------------
# symmetric INT4: q in [-7,7], stored as u in [0,15] via (q+8)

def quantize_conv_weight_int4_per_outchannel(w: torch.Tensor):
    # w shape: [out, in, kh, kw]
    wf = w.detach().float().cpu()
    out_ch = wf.shape[0]
    wf_reshaped = wf.view(out_ch, -1)

    max_abs = wf_reshaped.abs().max(dim=1).values.numpy()
    max_abs = np.maximum(max_abs, 1e-8)
    scales = (max_abs / 7.0).astype(np.float32)  # [out]

    q = np.round(wf_reshaped.numpy() / scales[:, None])
    q = np.clip(q, -7, 7).astype(np.int16)
    u = (q + 8).astype(np.uint8)  # [out, N]
    u = u.reshape(wf.shape)
    return u, scales

def quantize_linear_weight_int4_per_outchannel(w: torch.Tensor):
    # w shape: [out, in]
    wf = w.detach().float().cpu().numpy().astype(np.float32)
    out_ch = wf.shape[0]

    max_abs = np.max(np.abs(wf), axis=1)
    max_abs = np.maximum(max_abs, 1e-8)
    scales = (max_abs / 7.0).astype(np.float32)  # [out]

    q = np.round(wf / scales[:, None])
    q = np.clip(q, -7, 7).astype(np.int16)
    u = (q + 8).astype(np.uint8)
    return u, scales

def dequantize_conv_weight_int4_per_outchannel(u0_15: np.ndarray, scales: np.ndarray, shape):
    # u shape same as weights [out,in,kh,kw], scales [out]
    out = shape[0]
    q = u0_15.astype(np.int16) - 8
    q = q.reshape(out, -1).astype(np.float32)
    w = (q * scales[:, None]).reshape(shape)
    return torch.from_numpy(w)

def dequantize_linear_weight_int4_per_outchannel(u0_15: np.ndarray, scales: np.ndarray, shape):
    out = shape[0]
    q = u0_15.astype(np.int16) - 8
    q = q.reshape(out, -1).astype(np.float32)
    w = (q * scales[:, None]).reshape(shape)
    return torch.from_numpy(w)

def quantize_state_dict_int4_weightonly_perchannel(state_dict: dict):
    packed_store = {}
    reconstructed = {}
    total_bytes = 0

    for k, v in state_dict.items():
        if torch.is_tensor(v) and v.dtype.is_floating_point and v.ndim >= 2:
            shape = tuple(v.shape)

            # Conv2d weights
            if v.ndim == 4:
                u, scales = quantize_conv_weight_int4_per_outchannel(v)
                count = int(u.size)
                packed = pack_nibbles(u)

                packed_store[k] = {"shape": shape, "count": count, "scales": scales, "packed": packed}
                total_bytes += len(packed) + scales.nbytes  # include all scales

                u_rec = unpack_nibbles(packed, count).reshape(shape)
                reconstructed[k] = dequantize_conv_weight_int4_per_outchannel(u_rec, scales, shape)

            # Linear weights
            elif v.ndim == 2:
                u, scales = quantize_linear_weight_int4_per_outchannel(v)
                count = int(u.size)
                packed = pack_nibbles(u)

                packed_store[k] = {"shape": shape, "count": count, "scales": scales, "packed": packed}
                total_bytes += len(packed) + scales.nbytes

                u_rec = unpack_nibbles(packed, count).reshape(shape)
                reconstructed[k] = dequantize_linear_weight_int4_per_outchannel(u_rec, scales, shape)

            else:
                # (shouldn't happen for ResNet weights)
                reconstructed[k] = v.detach().cpu()

        else:
            # Keep BN/bias/running stats FP32
            reconstructed[k] = v.detach().cpu()

    return packed_store, total_bytes, reconstructed

def main():
    assert IMAGENET_VAL_DIR and os.path.isdir(IMAGENET_VAL_DIR), f"Bad IMAGENET_VAL_DIR: {IMAGENET_VAL_DIR}"
    device = "cpu"

    loader = build_imagenet_val_loader(IMAGENET_VAL_DIR, batch_size=128, workers=4)

    fp32 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    fp32.eval()
    fp32_size_mb = state_dict_size_mb(fp32.state_dict())

    packed_store, total_bytes, reconstructed_sd = quantize_state_dict_int4_weightonly_perchannel(fp32.state_dict())

    # sanity check a representative conv layer
    k = "conv1.weight"
    w0 = fp32.state_dict()[k].cpu()
    w1 = reconstructed_sd[k].cpu()
    print("conv1 mse:", torch.mean((w0 - w1) ** 2).item())

    int4_model = torchvision.models.resnet18(weights=None).to(device)
    int4_model.load_state_dict(reconstructed_sd, strict=True)
    int4_model.eval()

    t0 = time.time()
    top1, top5 = evaluate_top1_top5(int4_model, loader, device)
    t1 = time.time()

    model_size_mb = total_bytes / (1024 * 1024)
    compressed_size_mb = model_size_mb
    cr = fp32_size_mb / compressed_size_mb

    out = {
        "baseline": "PTQ_INT4_WEIGHT_ONLY_PER_CHANNEL",
        "model": "ResNet-18",
        "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
        "top1": top1,
        "top5": top5,
        "fp32_size_mb": fp32_size_mb,
        "model_size_mb": model_size_mb,
        "compressed_size_mb": compressed_size_mb,
        "cr_vs_fp32": cr,
        "eval_seconds": (t1 - t0),
        "device": device,
        "notes": "INT4 weight-only PTQ with per-output-channel scales for conv/linear; BN/bias kept FP32; evaluation uses reconstructed FP32 weights."
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()