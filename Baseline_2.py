#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 10 14:58:04 2026

@author: sohamgundewar
"""

# baseline_ptq_int8_fx_resnet18.py
import os, io, time, json
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from torch.ao.quantization import get_default_qconfig
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

IMAGENET_VAL_DIR = r"/datasets/imagenet_hf/val"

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
        _, pred = logits.topk(5, dim=1)  # [B, 5]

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
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available()
    )

def state_dict_size_mb(state_dict) -> float:
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    return len(buf.getvalue()) / (1024 * 1024)

@torch.no_grad()
def calibrate(prepared_model, loader, device, num_batches=50):
    prepared_model.eval()
    for i, (images, _) in enumerate(tqdm(loader, desc="calibrate")):
        if i >= num_batches:
            break
        images = images.to(device, non_blocking=True)
        prepared_model(images)

def main():
    assert IMAGENET_VAL_DIR and os.path.isdir(IMAGENET_VAL_DIR), f"Bad IMAGENET_VAL_DIR: {IMAGENET_VAL_DIR}"

    torch.backends.quantized.engine = "qnnpack"
    device = "cpu"

    loader = build_imagenet_val_loader(IMAGENET_VAL_DIR, batch_size=128, workers=4)

    fp32 = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    fp32.eval()


    example_inputs = (torch.randn(1, 3, 224, 224),)
    qconfig_dict = {"": get_default_qconfig("qnnpack")}
    prepared = prepare_fx(fp32, qconfig_dict, example_inputs)

    # Calibration (increase later for better accuracy)
    calib_batches = 150
    calibrate(prepared, loader, device=device, num_batches=calib_batches)

    int8_model = convert_fx(prepared).to(device)
    int8_model.eval()

    t0 = time.time()
    top1, top5 = evaluate_top1_top5(int8_model, loader, device)
    t1 = time.time()

    model_mb = state_dict_size_mb(int8_model.state_dict())

    compressed_mb = model_mb

    out = {
        "baseline": "PTQ_INT8_FX",
        "model": "ResNet-18",
        "dataset": "ImageNet-1k val (local ImageFolder numeric classes)",
        "top1": top1,
        "top5": top5,
        "model_size_mb": model_mb,
        "compressed_size_mb": compressed_mb,
        "cr_vs_fp32": None,  # fill later using FP32 size / compressed size
        "eval_seconds": (t1 - t0),
        "device": device,
        "calibration_batches": calib_batches,
        "quant_engine": torch.backends.quantized.engine,
    }
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()